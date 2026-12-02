# tileinfer

A small concurrent inference process for **variable-length** requests whose
outputs are written into **borrowed, preallocated buffers** from a shared pool.
A worker may only return its buffer once its encoding has fully finished.

No third-party dependencies: Python 3.9+ standard library only.

```
python3 -m unittest discover -s tests -v
python3 -m benchmarks.compare_pools --requests 30 --workers 4 --repeat 2 --oversize-every 10
```

## What is here

| file | role |
|---|---|
| `tileinfer/tensor.py` | `BufferView`: a float32 `memoryview` slice over a shared `bytearray` |
| `tileinfer/kernels.py` | deterministic toy model; writes an output `memoryview` in place |
| `tileinfer/pool.py` | `PagedPool` (size classes) and `UniformPool` (first-fit arena) |
| `tileinfer/engine.py` | `Server`: concurrent workers, leases, cancel, verify, interleaving |
| `benchmarks/compare_pools.py` | A/B the two pools, per-request cross-check, JSON report |
| `tests/test_tileinfer.py` | 27 tests over the contract, cancellation and interleaving |

## The buffer contract

1. The output size is known before encoding (`output_len(numel)`).
2. `pool.acquire(n)` returns a `Lease` whose `.view.view` is a float32 view
   into the shared buffer. Sizes come from the pool; no per-request `bytes`
   allocation is made for the result.
3. The kernel writes into that view chunk by chunk.
4. `lease.release()` happens in a `finally` block — success, cancellation and
   errors all return the buffer.
5. `release()` first fills the region with `NaN` and then drops the
   `memoryview`, so a request that keeps reading after returning its lease sees
   `NaN` or `ValueError` instead of another client's data.
6. After the last chunk, `encode` reads the whole region back and compares a
   weighted fold against the fold of the values it wrote. If any other writer
   touched the span (a lease returned early and re-issued), the fold differs and
   the request fails loudly instead of certifying corrupt output.

## Why a cancelled or oversized request cannot clobber a neighbour

* **Oversized results** are rejected *before* `acquire`, so they never hold a
  lease (`test_oversized_result_rejected_before_acquire`).
* **Cancellation** is polled between output chunks and raises `Cancelled`; the
  `finally` returns and poisons the lease. The next tenant gets a
  fully-rewritten region, and the cancelled client's own copy is poisoned.
* **Slow clients** hold their lease after encoding (simulating a slow reader)
  and cannot be re-issued to anyone else; `test_slow_client_holds_lease_then_result_still_correct`
  shows a second request completing correctly while the first holds its span.
* **Illegal early return** is covered by the commit fold
  (`test_early_release_is_detected_by_commit_fold`).

## Interleaving

Each encode yields (`time.sleep(0)`, dropping the GIL) every `yield_every`
output elements. `InterleaveTracker` records concurrent kernels; the tests
assert that at least two encodes are inside the kernel at once and that
individual requests observe peers mid-encode. The benchmark starts whole waves
together with a gate, so the overlap is reproducible rather than accidental.

## Pool comparison (size classes vs. uniform)

Same workload, `--requests 30 --workers 4 --repeat 2 --oversize-every 10`
(24 ok, 3 cancelled, 3 rejected; 51,480 output elements):

| pool | wall (median) | peak reserved | peak live | peak useful | reserved/useful | peak concurrent |
|---|---|---|---|---|---|---|
| paged (power-of-two classes) | 0.187 s | 93,952 B | 57,344 B | 37,444 B | **2.51x** | 4 |
| uniform (exact-size first fit) | 0.183 s | 65,804 B | 37,444 B | 37,444 B | **1.76x** | 4 |

* Paged never reserves less than it uses, but rounding every request up to a
  power-of-two class costs ~26 % of the peak (`peak_slack_bytes` 20,292 B).
  Allocation is O(#classes) regardless of request mix.
* Uniform has zero per-request rounding slack (`peak_live == peak_used`) and
  keeps 1.76x of peak *useful* bytes reserved, because its arena floor and
  fragmentation can leave holes. Its cost is first-fit search plus coalescing
  over a free list.

Every per-request result is cross-checked between the two runs by
`rid`/length/digest; the benchmark reports `0 output mismatches`.

## Caveats

* The "model" is a deterministic fold + ReLU + linear stack, not a real
  network. It exists to make every byte of the output verifiable and to make
  encoding long enough to overlap; timings show pool behaviour, not model
  quality.
* Python threads are GIL-bound: encodes interleave at yield points, not in
  parallel. Absolute wall times are therefore approximate; the buffer-peak and
  verification columns are the meaningful comparison.
* `UniformPool` never shrinks; both pools expose `close()` for teardown.
