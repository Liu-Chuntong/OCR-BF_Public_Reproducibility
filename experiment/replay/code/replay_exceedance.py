"""D10: replay the five paper policies and retain the full 20 s grid and exceptions."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from replay_reconstruction import BOUNDARY, BUDGETS, MODES, TARGETS, PROPOSED, rb, tag
from independent_power import grid_power

OUT = rb.ROOT.parent / "artifacts" / "exceedance_severity"
RUNS = OUT / "runs"
STEP = 20
CUT = int(BOUNDARY // STEP)
KEY = ["method", "reconstruction", "budget_kw", "alpha"]


def policy_run(name, jobs, arrays, b, alpha, replay):
    # The three price-based policies already return exact exception counts.
    # Require a zero count before allowing attribution without an event log.
    bounds = np.full(len(jobs), np.nan)
    if name in ("GLOBAL-RC20", "SCAR-RC20"):
        # Match the frozen run_batch.invoke parameters, adding per-job logging.
        prior = np.zeros((10, rb.N_BINS))
        edges = rb.RESIDUAL_MIN + np.arange(rb.N_BINS + 1) * rb.BIN_WIDTH
        prior[0] = 64 * np.diff(rb.norm.cdf(edges))
        cfg = json.loads((rb.OLD / "strong_frozen_config.json").read_text(encoding="utf-8"))
        gain = cfg.get(name, {}).get(str(b), .002)
        result = rb.simulate(*arrays, 4 if name == "GLOBAL-RC20" else 5,
                             980, b * 1000., .05, rb.norm.ppf(1 - alpha), prior,
                             BOUNDARY, float(jobs.arrival_s.max()), replay, True,
                             alpha, 20., gain, forced_bounds=bounds)
    else:
        result, _ = rb.invoke(name, jobs, arrays, b, alpha, replay, 256)
    assert int(result[4][2]) == np.isfinite(bounds).sum(), "Unlogged forced start"
    return result, bounds


def worker(name):
    jobs, arrays = rb.load()
    assert jobs.role.value_counts().to_dict() == {"test": 123541, "calibration": 42111}
    method = PROPOSED if name == "OCR-BF" else name
    rows = []
    for b in BUDGETS:
        for alpha in TARGETS:
            for replay, mode in enumerate(MODES):
                cell = tag(b, alpha, mode)
                result, bounds = policy_run(name, jobs, arrays, b, alpha, replay)
                starts, _, stats, launches, diag = result[:5]
                audit = rb.independent_audit(starts, jobs)
                stage = "robustness" if replay else "full"
                archived = rb.RESULTS / stage / "schedules" / f"{name}_{cell}.parquet"
                ref = pd.read_parquet(archived, columns=["source_row", "start_s"])
                np.testing.assert_array_equal(jobs.source_row, ref.source_row)
                np.testing.assert_array_equal(starts, ref.start_s)
                power, nodes = grid_power(starts, arrays[1], arrays[3], *arrays[7:10], replay)
                active = np.flatnonzero(nodes > 0)
                reg = np.where(active < CUT, 0, np.where(active * STEP <= arrays[0].max(), 1, 2))
                exceed = power[active] > b * 1000
                counts = np.column_stack([np.bincount(x, minlength=3) for x in (reg, reg[exceed])])
                np.testing.assert_array_equal(counts, stats[:, 8:10])
                k, e = counts[1:].sum(axis=0)
                test = rb.metric_rows(name, b * 1000., alpha, starts, jobs, stats,
                                      launches, diag, 0., mode)[1]
                assert test["risk_grid20s"] == e/k
                forced = np.flatnonzero(np.isfinite(bounds))
                assert np.all(bounds[forced] > 1000 * b)
                np.savez_compressed(RUNS / f"{method}_{cell}.npz", starts=starts,
                                    grid_w=power, used=nodes, forced=forced, bound_w=bounds[forced])
                rows.append(dict(method=method, reconstruction=mode, budget_kw=b, alpha=alpha,
                                 K=k, exceedances=e, risk=e/k, feasible=e/k <= alpha,
                                 wait_h=test["mean_wait_s"]/3600, slowdown=test["mean_slowdown"],
                                 full_forced=len(forced), full_K=counts[:, 0].sum(),
                                 full_exceedances=counts[:, 1].sum(), test_jobs=test["jobs"],
                                 full_jobs=audit["jobs_checked"], peak_nodes=audit["peak_nodes_independent"],
                                 schedule_verified=True, grid_verified=True))
                print(f"{method} {cell}: {e}/{k} forced={len(forced)}", flush=True)
                del result, ref, starts, power, nodes
    pd.DataFrame(rows).to_csv(RUNS / f"{method}.csv", index=False)
    return len(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    design = json.loads((rb.RESULTS / "frozen_design.json").read_text(encoding="utf-8"))
    for name, digest in design["source_sha256"].items():
        assert hashlib.sha256((rb.DEST / "code" / name).read_bytes()).hexdigest() == digest
    RUNS.mkdir(parents=True, exist_ok=True)
    print(sys.executable, flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(worker, n) for n in rb.METHODS]
        count = sum(f.result() for f in as_completed(futures))
    assert count == 90
    print("Verified 90 full replays.", flush=True)


if __name__ == "__main__":
    main()
