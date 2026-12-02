"""Preallocated output-buffer pools with two allocation strategies.

Contract that makes the pool safe:

* A caller *acquires* a region of a known size and receives a :class:`Lease`.
* The kernel writes results through ``lease.view`` (a float32 memoryview that
  aliases the shared backing buffer).
* The caller must not touch the region after ``lease.release()``.
* On ``release()`` every float slot is overwritten with ``NaN`` and the
  memoryview is released.  A request that reads its output early therefore
  either sees NaN or gets ``ValueError`` -- an early return becomes a test
  failure instead of silent corruption of a neighbour's result.
* Backing ``bytearray`` objects are allocated once and never resized while a
  view is exported (Python raises ``BufferError`` on that).  Capacity growth,
  when needed, appends a *new* segment/block.

Strategies:

``PagedPool``
    Power-of-two size classes.  A request takes the smallest class that fits.
    Each class holds a list of equally sized blocks; one lease per block.
    Rounding up is internal slack, but allocation is O(#classes) and a block
    can be reused immediately.

``UniformPool``
    One logical arena made of equal-ish segments; requests carve out
    exact-size spans through a first-fit free list with coalescing on free.
    No size classes, so no rounding slack, but external fragmentation can
    force a new segment even when the total free bytes would suffice.

Both expose ``acquire``, ``close`` and ``stats_snapshot``; the benchmark uses
the snapshot to compare peak reserved vs. peak useful bytes.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .tensor import BufferView

NAN_FILL = float("nan")


class Lease:
    """A checked-out region. ``release`` is idempotent and poisons contents."""

    __slots__ = ("pool", "view", "size", "reserved_bytes", "uid", "_released")

    def __init__(self, pool: "BasePool", view: BufferView, size: int,
                 reserved_bytes: int, uid: int):
        self.pool = pool
        self.view = view
        self.size = size                  # requested elems
        self.reserved_bytes = reserved_bytes  # bytes actually held for us
        self.uid = uid
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        # Poison before returning the span: any later read is NaN or raises.
        mv = self.view.view
        for i in range(self.size):
            mv[i] = NAN_FILL
        self.pool._reclaim(self)

    @property
    def released(self) -> bool:
        return self._released

    def __enter__(self) -> "Lease":
        return self

    def __exit__(self, *exc) -> None:
        self.release()


@dataclass
class PoolStats:
    requests: int = 0
    peak_reserved_bytes: int = 0   # high-water mark of memory taken from the OS
    peak_live_bytes: int = 0       # max simultaneous reserved bytes in leases
    peak_used_bytes: int = 0       # max simultaneous useful (requested) bytes
    peak_slack_bytes: int = 0      # max simultaneous (reserved - requested)
    peak_concurrent: int = 0
    live_bytes: int = 0
    used_bytes: int = 0
    concurrent: int = 0

    def snapshot(self) -> Dict[str, float]:
        return {
            "requests": self.requests,
            "peak_reserved_bytes": self.peak_reserved_bytes,
            "peak_live_bytes": self.peak_live_bytes,
            "peak_used_bytes": self.peak_used_bytes,
            "peak_slack_bytes": self.peak_slack_bytes,
            "peak_concurrent": self.peak_concurrent,
        }


class BasePool:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.stats = PoolStats()
        self.closed = False
        self._next_uid = 0

    def _new_uid(self) -> int:
        uid = self._next_uid
        self._next_uid += 1
        return uid

    def _note_acquire(self, used: int, reserved: int) -> None:
        s = self.stats
        s.requests += 1
        s.used_bytes += used
        s.live_bytes += reserved
        s.concurrent += 1
        s.peak_used_bytes = max(s.peak_used_bytes, s.used_bytes)
        s.peak_live_bytes = max(s.peak_live_bytes, s.live_bytes)
        s.peak_slack_bytes = max(s.peak_slack_bytes, s.live_bytes - s.used_bytes)
        s.peak_concurrent = max(s.peak_concurrent, s.concurrent)

    def _note_release(self, used: int, reserved: int) -> None:
        s = self.stats
        s.used_bytes -= used
        s.live_bytes -= reserved
        s.concurrent -= 1

    def _note_reserved(self, total_reserved: int) -> None:
        if total_reserved > self.stats.peak_reserved_bytes:
            self.stats.peak_reserved_bytes = total_reserved

    def acquire(self, size_elems: int, req_id: int = -1) -> Lease:
        raise NotImplementedError

    def _reclaim(self, lease: Lease) -> None:
        raise NotImplementedError

    def close(self) -> None:
        with self.lock:
            self.closed = True

    def stats_snapshot(self) -> Dict[str, float]:
        with self.lock:
            return self.stats.snapshot()


class PagedPool(BasePool):
    """Power-of-two size classes over equally sized blocks."""

    def __init__(self, classes: Optional[List[int]] = None):
        super().__init__()
        if classes is None:
            classes = [1 << p for p in range(6, 15)]  # 64 .. 16384 elems
        self.classes = sorted(classes)
        # class_elems -> blocks (each a bytearray of class_elems floats)
        self._blocks: Dict[int, List[bytearray]] = {}
        # class_elems -> free block indices
        self._free: Dict[int, List[int]] = {}
        self._reserved = 0
        # lease uid -> (class_elems, block_idx, offset_elems)
        self._where: Dict[int, Tuple[int, int, int]] = {}

    def _class_for(self, size_elems: int) -> int:
        for c in self.classes:
            if c >= size_elems:
                return c
        raise ValueError(
            f"request of {size_elems} elems exceeds largest class "
            f"{self.classes[-1]}"
        )

    def acquire(self, size_elems: int, req_id: int = -1) -> Lease:
        if size_elems <= 0:
            raise ValueError("size must be positive")
        cls = self._class_for(size_elems)
        with self.lock:
            if self.closed:
                raise RuntimeError("pool closed")
            blocks = self._blocks.setdefault(cls, [])
            free = self._free.setdefault(cls, [])
            if free:
                block_idx = free.pop()
            else:
                block_idx = len(blocks)
                blocks.append(bytearray(cls * 4))
                self._reserved += cls * 4
                self._note_reserved(self._reserved)
            owner = blocks[block_idx]
            view = BufferView(owner, 0, size_elems * 4)
            lease = Lease(self, view, size_elems, cls * 4, self._new_uid())
            self._where[lease.uid] = (cls, block_idx, 0)
            self._note_acquire(size_elems * 4, cls * 4)
        return lease

    def _reclaim(self, lease: Lease) -> None:
        with self.lock:
            if self.closed:
                return
            cls, block_idx, _ = self._where.pop(lease.uid)
            self._free.setdefault(cls, []).append(block_idx)
            self._note_release(lease.size * 4, lease.reserved_bytes)
            lease.view.release()

    def close(self) -> None:
        with self.lock:
            self.closed = True
            self._blocks.clear()
            self._free.clear()
            self._where.clear()


class UniformPool(BasePool):
    """First-fit free list over one logical arena of fixed growing segments.

    Exact-size spans: no rounding slack.  Segments are separate bytearrays so
    a segment is never resized while views are exported; external
    fragmentation (or simply a max-size request) can add a segment.
    """

    def __init__(self, segment_elems: int = 8192):
        super().__init__()
        self.segment_elems = max(64, int(segment_elems))
        # segment index -> bytearray
        self._segments: List[bytearray] = []
        # segment index -> sorted free [(offset_elems, size_elems)]
        self._free: Dict[int, List[List[int]]] = {}
        self._reserved = 0
        # lease uid -> (segment_idx, offset_elems, size_elems)
        self._where: Dict[int, Tuple[int, int, int]] = {}

    def _add_segment(self, elems: int) -> int:
        elems = max(elems, self.segment_elems)
        idx = len(self._segments)
        self._segments.append(bytearray(elems * 4))
        self._free[idx] = [[0, elems]]
        self._reserved += elems * 4
        self._note_reserved(self._reserved)
        return idx

    def _take_span(self, size_elems: int) -> Tuple[int, int]:
        """Return (segment_idx, offset_elems); caller holds the lock."""
        # First fit across segments in creation order.
        for idx in sorted(self._free):
            spans = self._free[idx]
            for i, (off, size) in enumerate(spans):
                if size >= size_elems:
                    if size == size_elems:
                        spans.pop(i)
                    else:
                        spans[i] = [off + size_elems, size - size_elems]
                    return idx, off
        idx = self._add_segment(size_elems)
        spans = self._free[idx]
        off, size = spans[0]
        if size == size_elems:
            spans.pop(0)
        else:
            spans[0] = [off + size_elems, size - size_elems]
        return idx, off

    def acquire(self, size_elems: int, req_id: int = -1) -> Lease:
        if size_elems <= 0:
            raise ValueError("size must be positive")
        with self.lock:
            if self.closed:
                raise RuntimeError("pool closed")
            seg, off = self._take_span(size_elems)
            owner = self._segments[seg]
            view = BufferView(owner, off * 4, size_elems * 4)
            lease = Lease(self, view, size_elems, size_elems * 4, self._new_uid())
            self._where[lease.uid] = (seg, off, size_elems)
            self._note_acquire(size_elems * 4, size_elems * 4)
        return lease

    def _reclaim(self, lease: Lease) -> None:
        with self.lock:
            if self.closed:
                return
            seg, off, size = self._where.pop(lease.uid)
            spans = self._free.setdefault(seg, [])
            spans.append([off, size])
            spans.sort()
            merged: List[List[int]] = []
            for o, n in spans:
                if merged and merged[-1][0] + merged[-1][1] == o:
                    merged[-1][1] += n
                else:
                    merged.append([o, n])
            self._free[seg] = merged
            self._note_release(size * 4, lease.reserved_bytes)
            lease.view.release()

    def close(self) -> None:
        with self.lock:
            self.closed = True
            self._segments.clear()
            self._free.clear()
            self._where.clear()
