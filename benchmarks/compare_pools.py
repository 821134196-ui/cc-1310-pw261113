"""Benchmark: size-class pooling vs. a single exact-size arena.

Runs the same variable-length request set against both pools, several times,
interleaving the computes, and reports:

* per-request outcome: status, expected vs. produced length, verification,
  and the digest (so two pools' outputs can be compared request by request),
* buffer peaks: peak reserved (OS bytes), peak live (lease bytes), peak
  useful (requested bytes), peak slack, peak concurrent requests,
* interleaving: peak simultaneous encodes and per-request overlap ticks,
* throughput under a few concurrency levels.

Output is a JSON document plus a short human-readable table.

Usage:
    python3 -m benchmarks.compare_pools               # default workload
    python3 -m benchmarks.compare_pools --json out.json
    python3 -m benchmarks.compare_pools --requests 48 --workers 8 --repeat 3
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tileinfer import (  # noqa: E402
    PagedPool,
    Request,
    Server,
    UniformPool,
    output_len,
)


def synth_requests(n: int, seed: int = 17,
                   cancel_every: int = 9,
                   slow_every: int = 7,
                   oversize_every: int = 0) -> List[Request]:
    """Deterministic mix of lengths, cancellations and slow clients.

    Lengths span two orders of magnitude; every ``cancel_every``-th request is
    cancelled at a fraction of its output, every ``slow_every``-th request
    holds its lease for a while like a slow reader.  ``oversize_every`` > 0
    adds a request whose result exceeds the cap (rejected before acquiring).
    """
    reqs: List[Request] = []
    for i in range(n):
        # Log-ish spread from 8 to 6000 input elements.
        mag = (seed * 7 + i * 53) % 100
        numel = 8 + int((mag / 100.0) ** 2 * 6000)
        if oversize_every and (i + 1) % oversize_every == 0:
            numel = 20000  # output 8192, above the default cap
        numel = max(1, numel)
        data = [float(((i * 31 + k * 17) % 101) - 50) / 7.0 for k in range(numel)]
        cancel_frac = 0.35 if (i + 1) % cancel_every == 0 else None
        slow = 0.003 if (i + 1) % slow_every == 0 else 0.0
        reqs.append(Request(i, data, numel,
                            cancel_at_frac=cancel_frac,
                            slow_client_s=slow,
                            yield_every=8))
    return reqs


def run_once(pool_kind: str, reqs: Sequence[Request], workers: int,
             max_result_elems: int) -> Dict[str, object]:
    if pool_kind == "paged":
        pool = PagedPool()
    elif pool_kind == "uniform":
        pool = UniformPool(segment_elems=1024)
    else:
        raise ValueError(pool_kind)
    server = Server(pool, max_result_elems=max_result_elems)
    t0 = time.perf_counter()
    results, tracker = server.run(reqs, workers=workers, gate=True)
    wall = time.perf_counter() - t0
    stats = pool.stats_snapshot()
    pool.close()

    by_status: Dict[str, int] = {}
    for r in results:
        by_status[r.status] = by_status.get(r.status, 0) + 1
    verified = sum(1 for r in results if r.verified)
    compute = [r.compute_s for r in results if r.status == "ok"]
    return {
        "pool": pool_kind,
        "workers": workers,
        "wall_s": round(wall, 6),
        "n": len(results),
        "by_status": by_status,
        "verified": verified,
        "verified_all_ok": verified == by_status.get("ok", 0),
        "compute_s_sum": round(sum(compute), 6),
        "compute_s_median": round(statistics.median(compute), 6) if compute else 0.0,
        "stats": stats,
        "interleave": tracker,
        "results": [r.as_dict() for r in results],
    }


def compare(requests_n: int, workers: int, repeat: int,
            max_result_elems: int, oversize_every: int = 0) -> Dict[str, object]:
    reqs = synth_requests(requests_n, oversize_every=oversize_every)
    payload = {
        "workload": {
            "requests": len(reqs),
            "input_elems_total": sum(r.numel for r in reqs),
            "output_elems_total": sum(output_len(r.numel) for r in reqs),
            "cancelled_planned": sum(1 for r in reqs if r.cancel_at_frac),
            "slow_clients": sum(1 for r in reqs if r.slow_client_s),
            "workers": workers,
            "max_result_elems": max_result_elems,
        },
        "runs": [],
    }
    for kind in ("paged", "uniform"):
        for rep in range(repeat):
            run = run_once(kind, reqs, workers, max_result_elems)
            run["repeat"] = rep
            payload["runs"].append(run)
    return payload


def cross_check(payload: Dict[str, object]) -> Dict[str, object]:
    """Per-request comparison: same rid must produce the same digest/length."""
    runs = payload["runs"]
    paged = next((r for r in runs if r["pool"] == "paged"), None)
    uniform = next((r for r in runs if r["pool"] == "uniform"), None)
    if not paged or not uniform:
        return {}
    p_by = {r["rid"]: r for r in paged["results"]}
    u_by = {r["rid"]: r for r in uniform["results"]}
    mismatches = []
    ok_mismatch = 0
    for rid in sorted(set(p_by) | set(u_by)):
        a, b = p_by.get(rid), u_by.get(rid)
        if a is None or b is None:
            mismatches.append({"rid": rid, "why": "missing in one run"})
            continue
        if a["status"] != b["status"]:
            mismatches.append({"rid": rid, "why": "status",
                               "paged": a["status"], "uniform": b["status"]})
        elif a["status"] == "ok" and (a["digest"] != b["digest"]
                                      or a["got_len"] != b["got_len"]):
            ok_mismatch += 1
            mismatches.append({"rid": rid, "why": "digest/length",
                               "paged": (a["digest"], a["got_len"]),
                               "uniform": (b["digest"], b["got_len"])})
    return {
        "requests_compared": len(p_by),
        "output_mismatches": ok_mismatch,
        "problems": mismatches,
    }


def summarize(payload: Dict[str, object]) -> str:
    lines = []
    w = payload["workload"]
    lines.append(
        f"workload: {w['requests']} requests, "
        f"{w['output_elems_total']} output elems, "
        f"{w['cancelled_planned']} cancellations, "
        f"{w['slow_clients']} slow clients, workers={w['workers']}")
    lines.append("")
    hdr = (f"{'pool':7} {'run':>3} {'wall s':>8} {'ok':>4} {'cxl':>4} "
           f"{'rej':>4} {'verif':>5} {'peak_res':>9} {'peak_live':>9} "
           f"{'peak_used':>9} {'slack':>7} {'conc':>4} {'peak_act':>8} {'overlap':>7}")
    lines.append(hdr)
    for r in payload["runs"]:
        s = r["stats"]
        i = r["interleave"]
        lines.append(
            f"{r['pool']:7} {r['repeat']:>3} {r['wall_s']:>8.3f} "
            f"{r['by_status'].get('ok', 0):>4} "
            f"{r['by_status'].get('cancelled', 0):>4} "
            f"{r['by_status'].get('too_large', 0):>4} "
            f"{r['verified']:>5} "
            f"{s['peak_reserved_bytes']:>9} {s['peak_live_bytes']:>9} "
            f"{s['peak_used_bytes']:>9} {s['peak_slack_bytes']:>7} "
            f"{s['peak_concurrent']:>4} {i['peak_active']:>8} "
            f"{i['overlap_observations']:>7}")
    lines.append("")
    for kind in ("paged", "uniform"):
        runs = [r for r in payload["runs"] if r["pool"] == kind]
        if not runs:
            continue
        waves = [r["wall_s"] for r in runs]
        med_wall = statistics.median(waves)
        peak_res = max(r["stats"]["peak_reserved_bytes"] for r in runs)
        peak_used = max(r["stats"]["peak_used_bytes"] for r in runs)
        lines.append(
            f"{kind:7} median wall {med_wall:.4f}s  peak reserved {peak_res}B  "
            f"peak useful {peak_used}B  ratio {peak_res / max(1, peak_used):.2f}x")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--requests", type=int, default=24)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--max-result-elems", type=int, default=4096)
    ap.add_argument("--oversize-every", type=int, default=0,
                    help="every Nth request returns a result above the cap")
    ap.add_argument("--json", type=str, default="")
    args = ap.parse_args(argv)

    payload = compare(args.requests, args.workers, args.repeat,
                      args.max_result_elems, args.oversize_every)
    payload["cross_check"] = cross_check(payload)
    print(summarize(payload))
    print()
    cc = payload["cross_check"]
    print(f"cross-check: {cc.get('requests_compared')} requests, "
          f"{cc.get('output_mismatches')} output mismatches, "
          f"{len(cc.get('problems', []))} problems")
    for p in cc.get("problems", [])[:10]:
        print("  ", p)
    if args.json:
        Path(args.json).write_text(json.dumps(payload, indent=2))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
