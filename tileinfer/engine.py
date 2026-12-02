"""Concurrent inference server over a shared output-buffer pool.

A worker follows this sequence for each request:

1. size the result and reject it up front if it exceeds the server cap,
2. acquire a lease (a borrowed region of the shared buffer),
3. run the encode kernel writing straight into the lease's float32 view,
4. verify the finished region against an independently computed reference,
5. hold the lease for a configurable "slow client" interval, then release.

The lease is released in a ``finally`` block no matter what happens, and
``Lease.release`` poisons the region, so a cancelled or failed request can
never leave live data behind for the next tenant.

Requests run on a thread pool; each encode yields between output chunks
(``time.sleep(0)``) so several genuinely-computing requests overlap in time.
``InterleaveTracker`` records when more than one request was inside the
kernel simultaneously.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from . import kernels
from .kernels import Cancelled, Model
from .pool import BasePool, Lease


@dataclass
class Request:
    rid: int
    data: Sequence[float]
    numel: int
    cancel_at_frac: Optional[float] = None   # cancel at first chunk >= frac*out
    slow_client_s: float = 0.0               # hold the lease this long after encode
    yield_every: int = 8                     # output elements between GIL yields
    # Set by the caller to a threading.Event to cancel from outside; the kernel
    # sees it at its next chunk boundary.
    cancel_event: Optional[threading.Event] = None


@dataclass
class Result:
    rid: int
    status: str                     # ok | cancelled | too_large | error
    expected_len: int = 0
    got_len: int = 0
    verified: bool = False
    digest: str = ""
    lease_reserved_bytes: int = 0
    acquire_wait_s: float = 0.0
    compute_s: float = 0.0
    hold_s: float = 0.0
    total_s: float = 0.0
    interleave_ticks: int = 0
    ticks_with_others: int = 0
    worker: str = ""
    detail: str = ""

    def as_dict(self) -> Dict[str, object]:
        return {
            "rid": self.rid,
            "status": self.status,
            "expected_len": self.expected_len,
            "got_len": self.got_len,
            "verified": self.verified,
            "digest": self.digest,
            "lease_reserved_bytes": self.lease_reserved_bytes,
            "acquire_wait_s": round(self.acquire_wait_s, 6),
            "compute_s": round(self.compute_s, 6),
            "hold_s": round(self.hold_s, 6),
            "total_s": round(self.total_s, 6),
            "interleave_ticks": self.interleave_ticks,
            "ticks_with_others": self.ticks_with_others,
            "worker": self.worker,
            "detail": self.detail,
        }


class InterleaveTracker:
    """Counts how many requests are inside the kernel at the same time."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.active = 0
        self.peak_active = 0
        self.overlap_observations = 0
        self.total_ticks = 0

    def enter(self) -> None:
        with self._lock:
            self.active += 1
            if self.active > self.peak_active:
                self.peak_active = self.active

    def exit(self) -> None:
        with self._lock:
            self.active -= 1

    def tick(self) -> bool:
        """Called from inside the kernel; True if another request is active."""
        with self._lock:
            self.total_ticks += 1
            others = self.active > 1
            if others:
                self.overlap_observations += 1
            return others

    def snapshot(self) -> Dict[str, int]:
        with self._lock:
            return {
                "peak_active": self.peak_active,
                "overlap_observations": self.overlap_observations,
                "total_ticks": self.total_ticks,
            }


class _StartGate:
    """Latch that releases the first ``n`` arrivals together, then stays open."""

    def __init__(self, n: int) -> None:
        self.n = max(0, n)
        self._lock = threading.Lock()
        self._arrived = 0
        self._event = threading.Event()
        if self.n == 0:
            self._event.set()

    def wait(self) -> None:
        with self._lock:
            self._arrived += 1
            if self._arrived >= self.n:
                self._event.set()
        self._event.wait()


class Server:
    def __init__(self, pool: BasePool, model: Optional[Model] = None,
                 max_result_elems: int = 4096) -> None:
        self.pool = pool
        self.model = model or Model()
        self.max_result_elems = max_result_elems

    def _run_one(self, req: Request, tracker: InterleaveTracker) -> Result:
        t0 = time.perf_counter()
        res = Result(rid=req.rid, status="error", worker=threading.current_thread().name)
        expected = self.model.output_len(req.numel)
        res.expected_len = expected
        if expected > self.max_result_elems:
            res.status = "too_large"
            res.detail = (f"result needs {expected} elems > cap "
                          f"{self.max_result_elems}; rejected before acquiring")
            res.total_s = time.perf_counter() - t0
            return res

        # Cancellation is decided from how much output is already committed.
        # The kernel polls between chunks, so a cancel fires at the next chunk
        # boundary at or after the requested fraction.
        def should_cancel(written: int, total: int) -> bool:
            if req.cancel_event is not None and req.cancel_event.is_set():
                return True
            if req.cancel_at_frac is None:
                return False
            return written >= max(1, int(req.cancel_at_frac * total))

        lease: Optional[Lease] = None
        ticks = {"n": 0, "others": 0}
        t_acq = time.perf_counter()
        try:
            try:
                lease = self.pool.acquire(expected, req_id=req.rid)
            except ValueError as exc:
                res.status = "too_large"
                res.detail = f"pool refused {expected} elems: {exc}"
                res.total_s = time.perf_counter() - t0
                return res
            res.acquire_wait_s = time.perf_counter() - t_acq
            res.lease_reserved_bytes = lease.reserved_bytes

            def yield_fn() -> None:
                time.sleep(0)  # release the GIL so other encodes can advance
                ticks["n"] += 1
                if tracker.tick():
                    ticks["others"] += 1

            tracker.enter()
            t_enc = time.perf_counter()
            try:
                written = self.model.encode(
                    req.data, req.numel, lease.view.view,
                    should_cancel=should_cancel, yield_fn=yield_fn,
                    yield_every=req.yield_every,
                )
            finally:
                tracker.exit()
            res.compute_s = time.perf_counter() - t_enc
            res.got_len = written

            # Hold the lease like a slow client would, then verify the region
            # is still exactly ours.
            t_hold = time.perf_counter()
            if req.slow_client_s:
                time.sleep(req.slow_client_s)
            res.hold_s = time.perf_counter() - t_hold

            got = lease.view.tolist()
            ref = self.model.reference(req.data, req.numel)
            res.verified = len(got) == len(ref) and all(
                a == b for a, b in zip(got, ref)
            )
            res.digest = kernels.digest(lease.view.view)
            res.status = "ok"
            res.interleave_ticks = ticks["n"]
            res.ticks_with_others = ticks["others"]
            if not res.verified:
                res.status = "error"
                res.detail = "verification mismatch"
            res.total_s = time.perf_counter() - t0
            return res
        except Cancelled as exc:
            res.status = "cancelled"
            res.detail = str(exc)
            res.interleave_ticks = ticks["n"]
            res.ticks_with_others = ticks["others"]
            res.total_s = time.perf_counter() - t0
            return res
        except Exception as exc:  # noqa: BLE001 - report, do not kill the batch
            res.status = "error"
            res.detail = f"{type(exc).__name__}: {exc}"
            res.total_s = time.perf_counter() - t0
            return res
        finally:
            if lease is not None:
                lease.release()

    def run(self, requests: Sequence[Request], workers: int = 4,
            gate: bool = False,
            tracker: Optional[InterleaveTracker] = None) -> tuple:
        """Run all requests; return (results sorted by rid, tracker snapshot)."""
        tracker = tracker or InterleaveTracker()
        gate_obj = _StartGate(min(workers, len(requests)) if gate else 0)
        results: List[Result] = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = {}
            for req in requests:
                if gate:
                    # The gate is waited on inside the worker before encoding;
                    # wrap so the executor task honours it.
                    futures[ex.submit(self._run_gated, gate_obj, req, tracker)] = req
                else:
                    futures[ex.submit(self._run_one, req, tracker)] = req
            for fut in as_completed(futures):
                results.append(fut.result())
        results.sort(key=lambda r: r.rid)
        return results, tracker.snapshot()

    def _run_gated(self, gate: _StartGate, req: Request,
                   tracker: InterleaveTracker) -> Result:
        gate.wait()
        return self._run_one(req, tracker)
