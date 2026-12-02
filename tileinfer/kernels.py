"""Pure-Python "model" kernels: a deterministic fold -> ReLU -> linear stack.

The kernels are intentionally slow relative to a memcpy so demand for output
buffers genuinely overlaps in time, and they are deterministic (no RNG) so
each result can be checked against a reference computed independently.

Every kernel takes an explicit output ``memoryview`` (float32) obtained from a
lease.  Nothing here knows about pooling or concurrency.

Output length is a function of input length, so request sizes vary the way
they do in a real server with variable-length prompts.
"""

from __future__ import annotations

import hashlib
import math
from typing import Callable, List, Optional, Sequence

# Fold width of the toy model.  Inputs of any length are folded to this width.
IN_DIM = 8
HIDDEN = 16
MIN_OUT = 16
MAX_OUT = 8192


class Cancelled(Exception):
    """Raised by ``encode`` when the cancellation callback says to stop."""


def output_len(numel: int) -> int:
    """Deterministic variable output size for an input of ``numel`` values."""
    if numel <= 0:
        raise ValueError("numel must be positive")
    return max(MIN_OUT, min(MAX_OUT, numel // 2))


class Model:
    """A tiny deterministic MLP-ish stack with fixed, index-derived weights."""

    def __init__(self, in_dim: int = IN_DIM, hidden: int = HIDDEN):
        self.in_dim = in_dim
        self.hidden = hidden
        self.w1 = [
            [math.sin(1.7 * (i + 1) + 0.37 * (j + 1)) for i in range(in_dim)]
            for j in range(hidden)
        ]
        self.b1 = [math.cos(0.11 * (j + 1)) for j in range(hidden)]

    def output_len(self, numel: int) -> int:
        return output_len(numel)

    def _hidden(self, data: Sequence[float], numel: int) -> List[float]:
        n = self.in_dim
        acc = [0.0] * n
        for k, v in enumerate(data):
            acc[k % n] += v if (k // n) % 2 == 0 else -v
        hid = [0.0] * self.hidden
        for j in range(self.hidden):
            s = self.b1[j]
            w = self.w1[j]
            for i in range(n):
                s += w[i] * acc[i]
            hid[j] = s if s > 0.0 else 0.0
        return hid

    def commit_fold(self, out: memoryview) -> float:
        """The fold ``encode`` uses for its commit check.

        Exposed so callers/benchmarks can re-run the check on a finished
        region that may have been (legitimately) held for a while.
        """
        fold = 0.0
        for j in range(len(out)):
            fold += out[j] * self.commit_weight(j)
        return fold

    def encode(self, data: Sequence[float], numel: int, out: memoryview,
               should_cancel: Optional[Callable[[int, int], bool]] = None,
               yield_fn: Optional[Callable[[], None]] = None,
               yield_every: int = 8) -> int:
        """Encode into ``out`` in place; return the number of values written.

        The view is filled *chunk by chunk*; at each chunk boundary
        ``should_cancel(written_so_far, total)`` is polled and ``yield_fn`` is
        called, so a thread can give the GIL to another request mid-decode.

        The final ``commit`` step reads back every value it just wrote and
        aborts with ``Cancelled`` if any of them changed underneath us.  This
        is what catches a buffer returned early or a neighbour aliasing this
        span: the writer always notices, not just the slow reader.
        """
        out_dim = len(out)
        if out_dim == 0:
            raise ValueError("empty output view")
        hid = self._hidden(data, numel)
        chunk = max(1, int(yield_every))
        # Running fold accumulated from the values we *wrote*: compared with a
        # fold read back from the shared region at commit time.
        written_fold = 0.0
        for start in range(0, out_dim, chunk):
            if should_cancel is not None and should_cancel(start, out_dim):
                raise Cancelled(f"cancelled at output {start}/{out_dim}")
            stop = min(out_dim, start + chunk)
            for j in range(start, stop):
                s = math.cos(0.23 * (j + 1))
                for i in range(self.hidden):
                    s += math.sin(0.53 * (i + 1) + 1.1 * (j + 1)) * hid[i]
                out[j] = s
                # Fold the *stored float32* value, not the double, so the
                # commit check compares like with like.
                written_fold += out[j] * self.commit_weight(j)
            if yield_fn is not None:
                yield_fn()
        # Commit: read the shared region back.  A region that was handed to a
        # neighbour (or poisoned by an early release) folds differently.
        if self.commit_fold(out) != written_fold:
            raise Cancelled("output region changed during commit (aliased lease)")
        if should_cancel is not None and should_cancel(out_dim, out_dim):
            raise Cancelled("cancelled before final commit")
        return out_dim

    @staticmethod
    def commit_weight(j: int) -> float:
        return 1.0 + (j % 7) * 0.125

    def reference(self, data: Sequence[float], numel: int) -> List[float]:
        """Compute the expected float32 output using a private buffer."""
        n = self.output_len(numel)
        buf = bytearray(n * 4)
        self.encode(data, numel, memoryview(buf).cast("f"))
        return memoryview(buf).cast("f").tolist()


def digest(view: memoryview) -> str:
    """Stable fingerprint of a finished output region (for logging)."""
    return hashlib.sha256(memoryview(view).cast("B")).hexdigest()[:16]
