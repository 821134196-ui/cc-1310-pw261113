"""Minimal tensor container backed by a memoryview of a shared byte buffer.

A borrowed output region is a ``BufferView``: a memoryview whose ``obj`` is the
owning buffer object, plus the slice of that view that belongs to one request.
Because it is a plain memoryview slice, the underlying allocation is shared by
all concurrent requests and nothing is copied to hand out a result.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Sequence


class BufferView:
    """A view onto ``owner[offset:offset+length]`` (``offset``/``length`` in bytes).

    ``owner`` is the object that actually owns memory (a ``bytearray`` from the
    pool).  The view does not own memory and must not outlive the lease that
    produced it.  ``view`` exposes the region as float32; ``len(view)`` is the
    number of float32 elements.
    """

    __slots__ = ("owner", "offset", "length", "view", "_released")

    def __init__(self, owner: Any, offset: int, length: int):
        if offset < 0 or length < 0:
            raise ValueError("negative offset/length")
        mv = memoryview(owner)
        if mv.nbytes < offset + length:
            raise ValueError(
                f"view [{offset}, {offset + length}) exceeds owner size {mv.nbytes}"
            )
        self.owner = owner
        self.offset = offset
        self.length = length
        # ``view`` is the request's slice as float32; it is what the kernel
        # writes through, so a lease returned early would be visible here.
        self.view: memoryview = mv[offset : offset + length].cast("f")
        self._released = False

    # -- sequence protocol -------------------------------------------------
    def __len__(self) -> int:
        return len(self.view)

    def __getitem__(self, idx):
        return self.view[idx]

    def __iter__(self):
        return iter(self.view)

    def __eq__(self, other) -> bool:
        if isinstance(other, BufferView):
            return self.view.tolist() == other.view.tolist()
        if isinstance(other, (list, tuple)):
            return self.view.tolist() == list(other)
        return NotImplemented

    def tolist(self) -> List[float]:
        return self.view.tolist()

    def copy_bytes(self) -> bytes:
        """Copy the current contents out; the only safe way to retain data."""
        return self.view.tobytes()

    def __repr__(self) -> str:
        return f"BufferView(offset={self.offset}, len={self.length})"

    def release(self) -> None:
        """Drop the memoryview so the buffer can be resized/native-released."""
        if self._released:
            return
        self._released = True
        try:
            self.view.release()
        except ValueError:
            pass

    @property
    def released(self) -> bool:
        return self._released


@dataclass
class Tensor:
    """Input tensor, float32, shape known up front.

    ``data`` is a sequence of floats, length == prod(shape).
    """

    data: Sequence[float]
    shape: Sequence[int]

    def __post_init__(self):
        self.shape = tuple(int(d) for d in self.shape)
        self.data = [float(x) for x in self.data]
        n = 1
        for d in self.shape:
            n *= d
        if n != len(self.data):
            raise ValueError(f"shape {self.shape} needs {n} values, got {len(self.data)}")

    def numel(self) -> int:
        return len(self.data)
