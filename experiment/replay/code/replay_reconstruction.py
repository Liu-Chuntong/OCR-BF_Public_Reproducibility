"""D2: paired closed-loop replays on the frozen PM100 workload."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

import run_batch as rb
from independent_power import grid_power

OUT = rb.ROOT.parent / "artifacts" / "trace_reconstruction"
MODES = ("phase", "interval20")
BUDGETS = (350, 500, 650)
TARGETS = (.01, .02, .05)
KEY = ["budget_kw", "alpha"]
BOUNDARY = (rb.TEST - rb.EPOCH).total_seconds()
PROPOSED = "OCR-BF"


def tag(budget, alpha, mode):
    return f"B{budget}_a{alpha:.2f}_{mode}"


def check_counts(starts, arrays, budget, replay, stats):
    """Reconstruct power by job, separately from the event-driven simulator."""
    total, used = grid_power(starts, arrays[1], arrays[3], *arrays[7:10], replay)
    active = np.flatnonzero(used > 0)
    t = 20 * active
    region = np.where(t < BOUNDARY, 0, np.where(t <= arrays[0].max(), 1, 2))
    exceeded = total[active] > budget * 1000
    counts = np.column_stack([np.bincount(r, minlength=3)
                              for r in (region, region[exceeded])])
    np.testing.assert_array_equal(counts, stats[:, 8:10])
    return counts


def run_method(method):
    jobs, arrays = rb.load()
    assert jobs.role.value_counts().to_dict() == {"test": 123541, "calibration": 42111}
    label = PROPOSED if method == "OCR-BF" else method
    rows = []
    for budget in BUDGETS:
        for alpha in TARGETS:
            for replay, mode in enumerate(MODES):
                cell = tag(budget, alpha, mode)
                t0 = time.perf_counter()
                result, _ = rb.invoke(method, jobs, arrays, budget, alpha, replay, 256)
                elapsed = time.perf_counter() - t0
                starts, _, stats, launches, diag = result[:5]
                audit = rb.independent_audit(starts, jobs)
                counts = check_counts(starts, arrays, budget, replay, stats)
                k, n = counts[1:].sum(axis=0)
                summary = rb.metric_rows(method, budget * 1000., alpha, starts, jobs,
                                         stats, launches, diag, elapsed, mode)[1]
                assert summary["role"] == "test" and summary["risk_grid20s"] == n / k
                stage = "robustness" if replay else "full"
                archive = rb.RESULTS / stage / "schedules" / f"{method}_{cell}.parquet"
                old = pd.read_parquet(archive, columns=["start_s", "source_row"])
                np.testing.assert_array_equal(old.source_row, jobs.source_row)
                changed = np.count_nonzero(starts != old.start_s.to_numpy())
                row = dict(method=label, reconstruction=mode, budget_kw=budget, alpha=alpha,
                           K=int(k), exceedances=int(n), risk=n / k, feasible=bool(n / k <= alpha),
                           wait_h=summary["mean_wait_s"] / 3600, slowdown=summary["mean_slowdown"],
                           test_jobs=summary["jobs"], replay_jobs=len(jobs),
                           peak_nodes=audit["peak_nodes_independent"], grid_verified=True,
                           archived_start_differences=int(changed),
                           K_calibration=int(counts[0, 0]), K_drain=int(counts[2, 0]),
                           drain_exceedances=int(counts[2, 1]))
                if label == PROPOSED:
                    np.save(OUT / "runs" / f"{cell}.npy", starts)
                    row["upper_correction_full"] = result[5][:, 4].sum()
                rows.append(row)
                print(f"{label} {cell}: K={k}, R={n / k:.6%}, "
                      f"wait={row['wait_h']:.4f}h, changed={changed}", flush=True)
                del result, starts, old
    pd.DataFrame(rows).to_csv(OUT / "runs" / f"{label}.csv", index=False)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", default=2, type=int)
    args = parser.parse_args()
    design = json.loads((rb.RESULTS / "frozen_design.json").read_text(encoding="utf-8"))
    for name, digest in design["source_sha256"].items():
        assert hashlib.sha256((rb.DEST / "code" / name).read_bytes()).hexdigest() == digest
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    print(sys.executable, flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_method, method) for method in rb.METHODS]
        count = sum(f.result() for f in as_completed(futures))
    assert count == 90
    print("Completed and independently checked", count, "full replays.", flush=True)


if __name__ == "__main__":
    main()
