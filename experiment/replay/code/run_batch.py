"""Full PM100 reruns, shared baselines, and mechanism ablations."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from pathlib import Path
import sys
import argparse
import json
import time
import numpy as np
import pandas as pd
from scipy.stats import norm

DEST = Path(__file__).resolve().parents[1]
ROOT = DEST.parent
sys.path.insert(0, str(ROOT / "code"))
from run_experiments import EPOCH, TEST, independent_audit, metric_rows, TRACE_COLUMNS
from innovation_simulator import simulate_innovation
from simulator import simulate, N_BINS, RESIDUAL_MIN, BIN_WIDTH
from independent_power import reconstruct_grid
from batch_simulator import simulate_batch

RESULTS = DEST / "results"
OLD = ROOT / "calibration" / "results_final"
COLS = ["time_s", "power_w", "bound_w", "nodes", "queued", "pred_mean_w",
        "held_power_w", "price_w_per_node", "price_margin_w", "active_jobs",
        "region", "target", "exceeded", "anchored"]
SOLVER_COLS = ["time_s", "profit", "upper", "expansions", "legacy_profit",
               "root_upper", "candidates", "selected", "price", "region"]
METHODS = ["OCR-BF", "DPB-BF", "MIR-BF", "GLOBAL-RC20", "SCAR-RC20"]
ABLATIONS = ["OCR-GREEDY", "OCR-NOANCHOR", "OCR-STATICMARGIN", "OCR-UNITREWARD"]


def load(calibration=False, smoke=False):
    jobs = pd.read_parquet(ROOT / "data" / "predictions.parquet")
    jobs = jobs[jobs.submit_time >= EPOCH].reset_index(drop=True)
    if calibration:
        jobs = jobs[jobs.role == "calibration"].reset_index(drop=True)
    if smoke:
        jobs = jobs.iloc[:1500].copy()
    jobs["arrival_s"] = (jobs.submit_time - EPOCH).dt.total_seconds()
    power = np.memmap(ROOT / "data" / "power.f32", mode="r", dtype=np.float32)
    arrays = [jobs.arrival_s.to_numpy(float), jobs.run_time.to_numpy(float),
              (jobs.time_limit.to_numpy(float) * 60).clip(1),
              jobs.num_nodes_req.to_numpy(np.int64), jobs.pred_mean_w.to_numpy(float),
              jobs.pred_sigma_w.to_numpy(float), jobs.low_power_flag.to_numpy(np.int64),
              jobs.power_offset.to_numpy(np.int64), jobs.power_length.to_numpy(np.int64), power]
    return jobs, arrays


def invoke(name, jobs, arrays, budget, target, replay=0, search_budget=256):
    if name.startswith(("LA-", "OCR-")):
        final_modes = {"OCR-BF": "INNOVVOL", "OCR-GREEDY": "INNOVVOL",
                       "OCR-NOINNOV": "MAXVOL", "OCR-NOVOLUME": "INNOV",
                       "OCR-NOANCHOR": "INNOVVOL"}
        mode = final_modes[name] if name.startswith("OCR-") else name.split("-")[1]
        objectives = {"RATE": 4, "COUNT": 5, "MAXVOL": 6, "SUMVOL": 7,
                      "ROOT": 8, "POWER15": 9, "NODEVOL": 10, "POWERVOL": 11,
                      "LEARN": 4, "LEARNVOL": 6, "LEARNCOUNT": 5,
                      "LEARNROOT": 8, "INNOV": 4, "INNOVROOT": 8,
                      "INNOVVOL": 6, "INNOVLEARN": 4}
        learned = mode.startswith("LEARN") or mode == "INNOVLEARN"
        group_ids = np.zeros(len(jobs), np.int64)
        group_count, group_sum = np.zeros(1), np.zeros(1)
        if learned:
            all_jobs = pd.read_parquet(ROOT / "data/predictions.parquet")
            fields = ["user_id", "partition", "num_nodes_req", "num_cores_req",
                      "num_gpus_req", "time_limit"]
            codes, _ = pd.factorize(pd.MultiIndex.from_frame(all_jobs[fields]), sort=False)
            lookup = pd.Series(codes, index=all_jobs.source_row)
            group_ids = lookup.loc[jobs.source_row].to_numpy(np.int64)
            fit = all_jobs.fit_label_available.to_numpy(bool)
            group_count = np.bincount(codes[fit], minlength=codes.max()+1).astype(float)
            group_sum = np.bincount(codes[fit], weights=all_jobs.run_time.to_numpy(float)[fit],
                                    minlength=codes.max()+1)
        cfg = json.loads((OLD / "frozen_config.json").read_text(encoding="utf-8"))
        result = simulate_batch(*arrays, int(name != "OCR-NOANCHOR"), 980, budget * 1000., target,
            cfg["selected_gain"]["1"][str(budget)], (TEST - EPOCH).total_seconds(),
            float(jobs.arrival_s.max()), replay,
            rank_runtime=jobs.pred_runtime_s.to_numpy(float), batch=name != "OCR-GREEDY",
            objective=objectives[mode], adaptive=False, initial_price=50.,
            search_budget=search_budget, joint_head=name.endswith("-JOINT"),
            group_ids=group_ids, group_count=group_count, group_sum=group_sum,
            learn_duration=learned, exposure_mode=int(mode.startswith("INNOV")))
        return result, COLS
    args = (1, 980, budget * 1000., target, 2.,
            (TEST - EPOCH).total_seconds(), float(jobs.arrival_s.max()))
    if name == "MIR-BF":
        cfg = json.loads((OLD / "frozen_config.json").read_text(encoding="utf-8"))
        args = (1, 980, budget * 1000., target, cfg["selected_gain"]["1"][str(budget)],
                args[-2], args[-1])
        result = simulate_innovation(*arrays, *args, replay)
        return result, COLS
    if name in ("GLOBAL-RC20", "SCAR-RC20"):
        prior = np.zeros((10, N_BINS))
        edges = RESIDUAL_MIN + np.arange(N_BINS + 1) * BIN_WIDTH
        prior[0] = 64 * np.diff(norm.cdf(edges))
        mode = {"GLOBAL-RC20": 4, "SCAR-RC20": 5}[name]
        strong = json.loads((OLD / "strong_frozen_config.json").read_text(encoding="utf-8"))
        gain = strong[name][str(budget)]
        result = simulate(*arrays, mode, 980, budget * 1000., .05,
                          norm.ppf(1 - target), prior, args[-2], args[-1],
                          replay, True, target if mode >= 4 else -1., 20., gain)
        return result, TRACE_COLUMNS
    anchor = int(name not in ("SDB-NOANCHOR", "RATE-NOANCHOR", "DPB-NOANCHOR"))
    args = (anchor, *args[1:])
    constant = name == "SDB-CONSTANT" or name.startswith(("DBF-", "RATE-", "DPB-"))
    if constant:
        cfg = json.loads((OLD / "frozen_config.json").read_text(encoding="utf-8"))
        args = (*args[:4], cfg["selected_gain"]["1"][str(budget)], *args[5:])
    objective = {"DBF-WAIT": 1, "DBF-RATE": 2, "DBF-LEGACY": 3}.get(
        name, 1 if name == "SDB-NORUNTIME" else 0)
    if name.startswith("RATE-"):
        objective = 4 if name == "RATE-NOAGING" else (1 if name == "RATE-NORUNTIME" else 2)
    if name.startswith("DPB-"):
        objective = 5 if name == "DPB-NORUNTIME" else 4
    result = simulate_batch(*arrays, *args, replay, rank_runtime=jobs.pred_runtime_s.to_numpy(float),
        batch=name not in ("SDB-GREEDY", "RATE-GREEDY", "DPB-GREEDY"), objective=objective,
        adaptive=not constant, initial_price=50. if name.startswith(("DBF-", "RATE-", "DPB-")) else 0.,
        search_budget=search_budget)
    return result, COLS


def run_one(name, budget, target, stage, replay=0, search_budget=256):
    out = RESULTS / stage
    for sub in ("schedules", "telemetry"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    tag = f"{name}_B{budget}_a{target:.2f}_{'phase' if replay == 0 else 'interval20'}"
    audit_file = out / (tag + "_audit.json")
    if audit_file.exists():
        print("SKIP", stage, tag, flush=True)
        return
    jobs, arrays = load(stage == "calibration", stage == "smoke")
    print("START", stage, tag, "jobs", len(jobs), flush=True)
    t0 = time.time()
    result, cols = invoke(name, jobs, arrays, budget, target, replay, search_budget)
    starts, trace, stats, launches, diag, account = result[:6]
    elapsed = time.time() - t0
    audit = independent_audit(starts, jobs)
    counts, peak, _ = reconstruct_grid(starts, arrays[1], arrays[3], arrays[7],
        arrays[8], arrays[9], budget * 1000., (TEST - EPOCH).total_seconds(),
        float(jobs.arrival_s.max()), replay)
    assert np.array_equal(counts, stats[:, 8:10]), (counts, stats[:, 8:10])
    audit.update({"independent_grid_checked": True, "independent_peak_w": peak,
                  "jobs_per_replay": len(jobs), "elapsed_s": elapsed,
                  "algorithm": name, "cap_kw": budget, "target": target})
    if name.startswith(("OCR-", "SDB", "DBF", "RATE", "DPB", "LA-")):
        identity = account[:, 2] - (account[:, 1] - account[:, 0] - account[:, 3] + account[:, 4])
        assert np.max(np.abs(identity)) < 1.e-5, identity
        assert np.allclose(account[:, 5], stats[:, 8])
        audit["controller_accounting_max_error"] = float(np.max(np.abs(identity)))
        labels = ["solves", "improvements_over_legacy_incumbent", "total_profit",
                  "total_upper", "total_expansions", "exact_solves",
                  "maximum_relative_gap", "max_expansions"]
        audit["solver"] = dict(zip(labels, map(float, result[7])))
        np.savez_compressed(out / "telemetry" / (tag + "_solver.npz"),
                            values=result[6], columns=SOLVER_COLS, summary=result[7])
    schedule = jobs[["source_row", "job_id", "role", "submit_time", "num_nodes_req",
                     "run_time", "pred_mean_w", "power_mean_w"]].copy()
    schedule["start_s"], schedule["finish_s"] = starts, starts + arrays[1]
    schedule["wait_s"] = starts - arrays[0]
    schedule.to_parquet(out / "schedules" / (tag + ".parquet"), index=False)
    np.savez_compressed(out / "telemetry" / (tag + ".npz"), values=trace, columns=cols, account=account)
    if (jobs.role == "test").any():
        rows = metric_rows(name, budget * 1000., target, starts, jobs, stats, launches, diag,
                           elapsed, "phase" if replay == 0 else "interval20")
    else:
        waits = starts - arrays[0]
        combined = stats.sum(axis=0)
        rows = [{"method": name, "budget_kw": budget, "alpha": target,
            "role": "calibration", "jobs": len(jobs),
            "mean_wait_s": float(np.mean(waits)),
            "mean_slowdown": float(np.mean(1 + waits / np.maximum(arrays[1], 60))),
            "risk_active": float(stats[0, 2] / max(stats[0, 1], 1)),
            "drained_risk_active": float(combined[2] / max(combined[1], 1)),
            "risk_grid20s": float(stats[0, 9] / max(stats[0, 8], 1)),
            "peak_power_kw": float(stats[:, 7].max() / 1000),
            "simulation_seconds": elapsed}]
    boundary = (TEST - EPOCH).total_seconds()
    rows[0]["restricted_wait_h"] = float(np.mean(
        np.minimum(starts[jobs.role == "calibration"], boundary)
        - arrays[0][jobs.role == "calibration"]) / 3600)
    pd.DataFrame(rows).to_csv(out / (tag + "_metrics.csv"), index=False)
    audit_file.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("DONE", tag, "wait_h", round(rows[-1]["mean_wait_s"] / 3600, 4),
          "risk", rows[-1]["risk_active"], "seconds", round(elapsed, 2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["smoke", "calibration", "full", "robustness", "search"], default="full")
    parser.add_argument("--method", default="OCR-BF")
    parser.add_argument("--budget", type=int)
    parser.add_argument("--target", type=float)
    parser.add_argument("--replay", type=int, default=0)
    parser.add_argument("--search-budget", type=int, default=256)
    args = parser.parse_args()
    for budget in ([args.budget] if args.budget else [350, 500, 650]):
        for target in ([args.target] if args.target else [.01, .02, .05]):
            run_one(args.method, budget, target, args.stage, args.replay, args.search_budget)


if __name__ == "__main__":
    main()
