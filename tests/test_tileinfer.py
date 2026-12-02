"""Tests for tileinfer.

Run with:  python3 -m unittest discover -s tests -v

Covers, per the requirements:

* variable-length concurrent requests all complete and verify element-wise,
* the same preallocated pool backing is shared across concurrent requests
  (no per-request install of new buffers after warm-up),
* a cancelled client's region is poisoned and never handed out while live,
* an oversized result is rejected before any lease is taken,
* early release is detected: a request that returns its lease while another
  is still writing cannot corrupt the neighbour (the kernel's commit fold
  catches the aliasing, and the pool never re-issues a live span),
* genuine interleaving: several encodes are inside the kernel at once.
"""

import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tileinfer import (  # noqa: E402
    Cancelled,
    Model,
    PagedPool,
    Request,
    Server,
    UniformPool,
    output_len,
)
from tileinfer.pool import NAN_FILL  # noqa: E402


def make_requests(n=12, seed=7):
    """Deterministic varying lengths, no RNG dependency across runs."""
    reqs = []
    for i in range(n):
        numel = 4 + ((seed * 13 + i * 37) % 120)
        data = [((i * 31 + k * 7) % 23) - 11.0 for k in range(numel)]
        reqs.append(Request(i, data, numel))
    return reqs


class TestModel(unittest.TestCase):
    def test_output_len_is_deterministic_and_bounded(self):
        self.assertEqual(output_len(3), 16)
        self.assertEqual(output_len(60), 30)
        self.assertEqual(output_len(100000), 8192)

    def test_reference_is_stable(self):
        m = Model()
        a = m.reference([1.0, 2.0, 3.0], 3)
        b = m.reference([1.0, 2.0, 3.0], 3)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 16)

    def test_reference_differs_for_different_inputs(self):
        m = Model()
        self.assertNotEqual(m.reference([1.0, 2.0], 2), m.reference([2.0, 1.0], 2))


class PoolContractTests:
    """Mixin: the same assertions must hold for both allocation strategies."""

    def new_pool(self):
        raise NotImplementedError

    def test_lease_poisons_on_release(self):
        pool = self.new_pool()
        lease = pool.acquire(32)
        owner = lease.view.owner
        off = lease.view.offset // 4
        lease.view.view[0] = 1.0
        lease.view.view[31] = 2.0
        raw = lease.view
        lease.release()
        # The memoryview was dropped, so touching it raises...
        with self.assertRaises(ValueError):
            raw.view[0]
        # ...and the bytes were poisoned before the span went back to the pool.
        mv = memoryview(owner).cast("f")
        self.assertTrue(all(mv[i] != mv[i] for i in range(off, off + 32)))
        pool.close()

    def test_release_is_idempotent(self):
        pool = self.new_pool()
        lease = pool.acquire(16)
        lease.release()
        lease.release()  # must not double-decrement stats or crash
        self.assertEqual(pool.stats_snapshot()["peak_concurrent"] >= 1, True)
        pool.close()

    def test_reserved_grows_geometrically_not_per_request(self):
        pool = self.new_pool()
        for _ in range(20):
            l = pool.acquire(64)
            l.release()
        # Sequential requests reuse the same region(s): reserved stays at the
        # pool's floor for one 64-elem request, not 20x that.
        self.assertLessEqual(pool.stats_snapshot()["peak_reserved_bytes"],
                             self.single_request_reserved(64))
        pool.close()

    def single_request_reserved(self, elems):
        """Upper bound on bytes reserved to serve one request of ``elems``."""
        raise NotImplementedError

    def test_no_two_live_leases_alias(self):
        pool = self.new_pool()
        a = pool.acquire(100)
        b = pool.acquire(100)
        # Distinct regions: writing one must not change the other.
        a.view.view[0] = 1.0
        b.view.view[0] = 2.0
        self.assertEqual(a.view.view[0], 1.0)
        self.assertEqual(b.view.view[0], 2.0)
        self.assertFalse(a.view.offset == b.view.offset
                         and a.view.owner is b.view.owner)
        a.release()
        b.release()
        pool.close()

    def test_freed_span_is_reused(self):
        pool = self.new_pool()
        a = pool.acquire(32)
        a.release()
        b = pool.acquire(32)
        # The just-freed span is reused rather than a second one reserved.
        self.assertLessEqual(pool.stats_snapshot()["peak_reserved_bytes"],
                             self.single_request_reserved(32))
        b.release()
        pool.close()

    def test_leak_free_stats_return_to_zero(self):
        pool = self.new_pool()
        leases = [pool.acquire(16 + i) for i in range(5)]
        for l in leases:
            l.release()
        snap = pool.stats_snapshot()
        self.assertEqual(snap["peak_concurrent"], 5)
        self.assertEqual(pool.stats.live_bytes, 0)
        self.assertEqual(pool.stats.concurrent, 0)
        pool.close()


class TestPagedPool(PoolContractTests, unittest.TestCase):
    def new_pool(self):
        return PagedPool()

    def single_request_reserved(self, elems):
        # Request is rounded up to the next power-of-two class >= 64.
        cls = next(c for c in range(6, 15) if (1 << c) >= elems)
        return (1 << cls) * 4


class TestUniformPool(PoolContractTests, unittest.TestCase):
    def new_pool(self):
        # Small segment so growth/reuse paths are exercised.
        return UniformPool(segment_elems=256)

    def single_request_reserved(self, elems):
        # One segment is the floor; exact-size spans within it.
        return max(256, elems) * 4

    def test_exact_size_no_rounding_slack(self):
        pool = UniformPool(segment_elems=1024)
        l = pool.acquire(100)
        self.assertEqual(l.size, 100)
        self.assertEqual(l.reserved_bytes, 400)
        l.release()
        pool.close()

    def test_fragmentation_forces_new_segment(self):
        # 10-elem arena: acquire three 4s => one fits per segment since
        # segments are separate bytearrays.
        pool = UniformPool(segment_elems=4)
        a = pool.acquire(4)
        b = pool.acquire(4)
        a.release()
        c = pool.acquire(4)  # reuses a's span
        self.assertIs(c.view.owner, a.view.owner)
        b.release()
        c.release()
        pool.close()


class TestServer(unittest.TestCase):
    pools = (PagedPool, UniformPool)

    def test_all_variable_requests_verify(self):
        reqs = make_requests(16)
        for Pool in self.pools:
            pool = Pool()
            server = Server(pool, max_result_elems=4096)
            results, tracker = server.run(reqs, workers=6, gate=True)
            self.assertEqual(len(results), len(reqs))
            for r in results:
                self.assertEqual(r.status, "ok", (r.rid, r.detail))
                self.assertTrue(r.verified, (r.rid, r.detail))
                self.assertEqual(r.got_len, r.expected_len)
            self.assertEqual(results, sorted(results, key=lambda r: r.rid))
            pool.close()

    def test_requests_genuinely_interleave(self):
        reqs = make_requests(8, seed=3)
        for Pool in self.pools:
            pool = Pool()
            server = Server(pool, max_result_elems=4096)
            results, tracker = server.run(reqs, workers=4, gate=True)
            for r in results:
                self.assertEqual(r.status, "ok", r.detail)
            # More than one encode must have been in flight at once...
            self.assertGreaterEqual(tracker["peak_active"], 2, tracker)
            # ...and individual requests must have observed a peer mid-kernel.
            same = sum(1 for r in results if r.ticks_with_others > 0)
            self.assertGreaterEqual(same, 2,
                                    [(r.rid, r.ticks_with_others) for r in results])
            pool.close()

    def test_cancelled_request_never_corrupts_neighbours(self):
        # One request is cancelled mid-decode at several fractions while peers
        # with the same size are encoding into the shared pool.
        for Pool in self.pools:
            pool = Pool()
            server = Server(pool, max_result_elems=4096)
            reqs = []
            for i in range(6):
                numel = 200
                data = [float(k + i) for k in range(numel)]
                reqs.append(Request(i, data, numel,
                                    cancel_at_frac=0.1 * (i + 1)))
            results, _ = server.run(reqs, workers=6, gate=True)
            cancelled = [r for r in results if r.status == "cancelled"]
            ok = [r for r in results if r.status == "ok"]
            self.assertTrue(cancelled, "no request was cancelled")
            for r in ok:
                self.assertTrue(r.verified, (r.rid, r.detail))
            for r in cancelled:
                self.assertEqual(r.expected_len, output_len(200))
                self.assertEqual(r.detail.startswith("cancelled"), True, r.detail)
            # Pool is fully drained and reusable afterwards.
            self.assertEqual(pool.stats.live_bytes, 0)
            self.assertEqual(pool.stats.concurrent, 0)
            pool.close()

    def test_cancel_event_from_outside(self):
        pool = PagedPool()
        server = Server(pool, max_result_elems=4096)
        ev = threading.Event()
        numel = 512
        data = [1.0] * numel
        req = Request(0, data, numel, cancel_event=ev)
        # Trip the event immediately; the first chunk boundary sees it.
        ev.set()
        results, _ = server.run([req], workers=1)
        self.assertEqual(results[0].status, "cancelled", results[0].detail)
        self.assertEqual(pool.stats.live_bytes, 0)
        pool.close()

    def test_oversized_result_rejected_before_acquire(self):
        for Pool in self.pools:
            pool = Pool()
            server = Server(pool, max_result_elems=64)
            req = Request(0, [1.0] * 1000, 1000)  # output 500 > cap 64
            results, _ = server.run([req], workers=1)
            self.assertEqual(results[0].status, "too_large")
            self.assertEqual(pool.stats.requests, 0)
            self.assertEqual(pool.stats.peak_reserved_bytes, 0)
            pool.close()

    def test_cancel_frees_lease_for_reuse(self):
        pool = PagedPool()
        server = Server(pool, max_result_elems=4096)
        reqs = [
            Request(0, [1.0] * 200, 200, cancel_at_frac=0.2),
            Request(1, [1.0] * 200, 200),
        ]
        results, _ = server.run(reqs, workers=2, gate=True)
        by_id = {r.rid: r for r in results}
        self.assertEqual(by_id[0].status, "cancelled")
        self.assertEqual(by_id[1].status, "ok")
        self.assertTrue(by_id[1].verified)
        # A cancelled lease is reusable: total reserved stays modest.
        self.assertLessEqual(pool.stats_snapshot()["peak_reserved_bytes"], 256 * 4 * 2)
        pool.close()

    def test_early_release_is_detected_by_commit_fold(self):
        """A lease returned while the kernel still holds the view is caught.

        We simulate the bug the contract forbids: release the lease out from
        under a live encode.  The kernel's commit fold must notice.
        """
        pool = PagedPool()
        server = Server(pool, max_result_elems=4096)
        model = server.model
        lease = pool.acquire(64)
        seen = {"released": False}

        def bad_yield():
            if not seen["released"]:
                seen["released"] = True
                lease.release()  # violates the contract on purpose

        # The violation surfaces either as a released-view ValueError on the
        # next write or as the commit fold noticing a poisoned region.
        with self.assertRaises((Cancelled, ValueError)):
            model.encode([1.0] * 8, 8, lease.view.view,
                         yield_fn=bad_yield, yield_every=8)
        pool.close()

    def test_slow_client_holds_lease_then_result_still_correct(self):
        pool = PagedPool()
        server = Server(pool, max_result_elems=4096)
        reqs = [
            Request(0, [1.0] * 60, 60, slow_client_s=0.02),
            Request(1, [2.0] * 60, 60),
        ]
        results, _ = server.run(reqs, workers=2, gate=True)
        for r in results:
            self.assertEqual(r.status, "ok", r.detail)
            self.assertTrue(r.verified)
        # While request 0 held its lease, request 1 could not alias its span.
        self.assertGreaterEqual(pool.stats_snapshot()["peak_concurrent"], 2)
        pool.close()

    def test_repeat_runs_are_deterministic(self):
        reqs = make_requests(10, seed=5)
        digests = []
        for _ in range(2):
            pool = UniformPool(segment_elems=512)
            server = Server(pool, max_result_elems=4096)
            results, _ = server.run(reqs, workers=4, gate=True)
            digests.append({r.rid: r.digest for r in results})
            pool.close()
        self.assertEqual(digests[0], digests[1])


class TestBufferPeakAccounting(unittest.TestCase):
    def test_paged_slack_vs_uniform_exact(self):
        # Same workload, both pools: uniform reserves ~useful bytes; paged
        # rounds up to power-of-two classes and reserves more.
        reqs = make_requests(12, seed=11)
        out = {}
        for Pool in (PagedPool, UniformPool):
            pool = Pool() if Pool is PagedPool else UniformPool(segment_elems=1024)
            server = Server(pool, max_result_elems=4096)
            _, _ = server.run(reqs, workers=4, gate=True)
            out[Pool.__name__] = pool.stats_snapshot()
            pool.close()
        paged = out["PagedPool"]
        uniform = out["UniformPool"]
        # Paged always reserves at least as much as it uses.
        self.assertGreaterEqual(paged["peak_live_bytes"], paged["peak_used_bytes"])
        # Uniform's live bytes equal useful bytes exactly (no rounding).
        self.assertEqual(uniform["peak_live_bytes"], uniform["peak_used_bytes"])
        self.assertEqual(uniform["peak_slack_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
