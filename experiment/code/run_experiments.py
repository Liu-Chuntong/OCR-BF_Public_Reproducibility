"""Run full chronological queue replays and freeze validation-only choices."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
from pathlib import Path
import argparse
import json
import time
import importlib.metadata
import platform
import numpy as np
import pandas as pd
from scipy.stats import norm
from simulator import simulate, N_BINS, RESIDUAL_MIN, BIN_WIDTH
from independent_power import reconstruct_grid

ROOT = Path(__file__).resolve().parents[1]
EPOCH = pd.Timestamp("2020-07-01", tz="UTC")
TEST = pd.Timestamp("2020-08-01", tz="UTC")
METHODS = {"NODE-EASY": 0, "POINT-BF": 1, "MARGIN-BF": 2, "GAUSS-BF": 3,
           "GLOBAL-BF": 4, "SCAR-BF": 5, "FROZEN-SCAR": 6}
TRACE_COLUMNS = ["time_s", "power_w", "bound_w", "nodes", "queued", "pred_mean_w",
                 "pred_sigma_w", "low_fraction", "q_global", "q_context", "context", "active_jobs", "region", "live_alpha"]


def metric_rows(name, budget, alpha, starts, jobs, stats, launches, diagnostic, elapsed, replay):
    waits = starts - jobs["arrival_s"].to_numpy()
    out = []
    for role, m, region in (("calibration", jobs.role == "calibration", 0), ("test", jobs.role == "test", 1)):
        values = waits[m]
        s = stats[region].copy()
        if role == "test":
            s[:7] += stats[2, :7]
            s[7] = max(s[7], stats[2, 7])
            s[8:] += stats[2, 8:]
        out.append({
            "method": name, "budget_kw": budget / 1000, "alpha": alpha, "role": role,
            "replay": replay, "jobs": int(m.sum()), "mean_wait_s": float(np.mean(values)),
            "median_wait_s": float(np.median(values)), "p95_wait_s": float(np.quantile(values, .95)),
            "p99_wait_s": float(np.quantile(values, .99)), "max_wait_s": float(np.max(values)),
            "mean_slowdown": float(np.mean((values + jobs.loc[m, "run_time"].to_numpy()) / np.maximum(jobs.loc[m, "run_time"].to_numpy(), 60))),
            "starved_over_24h_fraction": float(np.mean(values > 86400)),
            "risk_active": float(s[2] / max(s[1], 1)), "risk_calendar": float(s[2] / max(s[0], 1)),
            "risk_fixed_arrival_window": float(stats[region, 2] / max(stats[region, 0], 1)),
            "risk_grid20s": float(s[9] / max(s[8], 1)),
            "bound_miss_active": float(s[4] / max(s[1], 1)),
            "excess_energy_kwh": float(s[3] / 3.6e6), "peak_power_kw": float(s[7] / 1000),
            "node_utilization": float(s[5] / max(s[0], 1) / 980),
            "replay_power_integral_kwh": float(s[6] / 3.6e6),
            "launch_risk": float(launches[region, 1] / max(launches[region, 0], 1)),
            "launch_bound_miss": float(launches[region, 2] / max(launches[region, 0], 1)),
            "max_queued": int(diagnostic[0]), "max_nodes": int(diagnostic[1]),
            "forced_solo_jobs": int(diagnostic[2]), "saturated_feedback": int(diagnostic[3]),
            "runtime_over_limit": int(diagnostic[4]), "simulation_seconds": elapsed,
        })
    return out


def independent_audit(starts, jobs):
    arrival = jobs.arrival_s.to_numpy()
    runtime = jobs.run_time.to_numpy()
    nodes = jobs.num_nodes_req.to_numpy()
    times = np.concatenate([starts, starts + runtime])
    delta = np.concatenate([nodes, -nodes])
    # Combine simultaneous arrivals/departures before checking occupancy.
    order = np.argsort(times, kind="stable")
    t, d = times[order], delta[order]
    edges = np.r_[np.flatnonzero(t[1:] != t[:-1]), len(t) - 1]
    occupancy = np.cumsum(d)[edges]
    assert np.min(starts - arrival) >= -1.e-7
    assert np.min(starts) >= 0
    assert occupancy.max() <= 980
    assert occupancy.min() >= 0 and occupancy[-1] == 0
    return {"jobs_checked": len(starts), "peak_nodes_independent": int(occupancy.max()),
            "minimum_wait_s": float(np.min(starts - arrival)), "all_started": bool(np.all(starts >= 0)),
            "exact_trace_energy_kwh": float(np.sum(jobs.power_mean_w.to_numpy() * runtime) / 3.6e6)}


def select_configs(metrics):
    chosen = []
    for budget in sorted(metrics.budget_kw.unique()):
        cal = metrics[(metrics.role == "calibration") & (metrics.budget_kw == budget) & (metrics.replay == "phase")]
        # Multiple common observed-risk ceilings expose feasibility rather than
        # assuming a nominal alpha produces the same realized risk.
        for ceiling in (.01, .05, .10):
            for name in METHODS:
                candidate = cal[(cal.method == name) & (cal.risk_active <= ceiling)]
                if candidate.empty:
                    chosen.append({"budget_kw": budget, "risk_ceiling": ceiling, "method": name,
                                   "feasible_on_calibration": False, "alpha": None})
                else:
                    best = candidate.sort_values(["mean_wait_s", "risk_active"]).iloc[0]
                    chosen.append({"budget_kw": budget, "risk_ceiling": ceiling, "method": name,
                                   "feasible_on_calibration": True, "alpha": float(best.alpha),
                                   "calibration_risk": float(best.risk_active),
                                   "calibration_wait_s": float(best.mean_wait_s)})
    return pd.DataFrame(chosen)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--extra", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    jobs = pd.read_parquet(ROOT / "data" / "predictions.parquet")
    jobs = jobs[jobs.submit_time >= EPOCH].reset_index(drop=True)
    jobs["arrival_s"] = (jobs.submit_time - EPOCH).dt.total_seconds()
    power = np.memmap(ROOT / "data" / "power.f32", mode="r", dtype=np.float32)
    arrays = [
        jobs.arrival_s.to_numpy(dtype=np.float64), jobs.run_time.to_numpy(dtype=np.float64),
        (jobs.time_limit.to_numpy(dtype=np.float64) * 60).clip(1),
        jobs.num_nodes_req.to_numpy(dtype=np.int64), jobs.pred_mean_w.to_numpy(dtype=np.float64),
        jobs.pred_sigma_w.to_numpy(dtype=np.float64), jobs.low_power_flag.to_numpy(dtype=np.int64),
        jobs.power_offset.to_numpy(dtype=np.int64), jobs.power_length.to_numpy(dtype=np.int64), power,
    ]
    edges = RESIDUAL_MIN + np.arange(N_BINS + 1) * BIN_WIDTH
    prior = np.zeros((10, N_BINS))
    prior[0] = 64 * np.diff(norm.cdf(edges))
    boundary = (TEST - EPOCH).total_seconds()
    last_arrival = jobs.arrival_s.max()
    schedule_dir = ROOT / "results" / "schedules"
    trace_dir = ROOT / "results" / "telemetry"
    schedule_dir.mkdir(exist_ok=True)
    trace_dir.mkdir(exist_ok=True)
    config = {
        "budgets_kw": [350, 500, 650], "alphas": [.01, .05, .10],
        "candidate_window": 64, "telemetry_s": 20, "saved_telemetry_s": 60,
        "feedback_s": 300, "feedback_half_life_hours": 24, "prior_mass": 64,
        "capacity_nodes": 980, "simulated_rows": len(jobs), "methods": METHODS,
        "epoch": str(EPOCH), "test_boundary": str(TEST), "seed": 20261014,
        "prediction_features_exclude": ["run_time", "start_time", "end_time", "power arrays", "allocated resource fields"],
    }
    (ROOT / "results" / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    environment = {"python": platform.python_version(), "platform": platform.platform(),
                   "packages": {name: importlib.metadata.version(name) for name in
                                ["numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "numba", "matplotlib"]},
                   "cuda_used": False, "reason": "Installed PyTorch is CPU-only; streaming compiled replay is the bottleneck."}
    (ROOT / "logs" / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    if args.smoke:
        # This is a feasibility test only, never an experimental result.
        n = 1500
        smoke_arrays = [x[:n] for x in arrays[:-1]] + [power]
        t0 = time.time()
        result = simulate(*smoke_arrays, 5, 980, 500000., .05, norm.ppf(.95), prior,
                          boundary, smoke_arrays[0][-1])
        print("SMOKE", independent_audit(result[0], jobs.iloc[:n]), "elapsed", time.time() - t0, flush=True)
        return
    rows, audits = [], {}
    metrics_path = ROOT / "results" / "metrics.csv"
    if metrics_path.exists() and not args.force:
        rows = pd.read_csv(metrics_path).to_dict("records")
    audit_path = ROOT / "results" / "schedule_audit.json"
    if audit_path.exists() and not args.force:
        audits = json.loads(audit_path.read_text(encoding="utf-8"))
    grid = []
    if not args.extra:
        for budget in config["budgets_kw"]:
            for name in METHODS:
                if name == "FROZEN-SCAR":
                    if budget != 500:
                        continue
                    alphas = [.05]
                else:
                    alphas = config["alphas"] if METHODS[name] >= 3 else [.05]
                for alpha in alphas:
                    grid.append((name, budget, alpha, "phase"))
    else:
        for name in ("GAUSS-BF", "GLOBAL-BF", "SCAR-BF"):
            grid.append((name, 500, .05, "interval20"))
        grid.append(("SCAR-NOAGE", 500, .05, "phase"))
        for budget in (350, 500, 650):
            for target in (.01, .02, .05):
                for name in ("GLOBAL-RC", "SCAR-RC"):
                    grid.append((name, budget, target, "phase"))
    for number, (name, budget, alpha, replay) in enumerate(grid):
        tag = f"{name}_B{budget}_a{alpha:.2f}_{replay}"
        if tag in audits and (schedule_dir / f"{tag}.parquet").exists():
            print(f"resume skip {tag}", flush=True)
            continue
        mode = 4 if name == "GLOBAL-RC" else METHODS.get(name, 5)
        risk_target = alpha if name.endswith("-RC") else -1.
        initial_alpha = .05 if risk_target > 0 else alpha
        started = time.time()
        print(f"[{number + 1}/{len(grid)}] full replay {tag}; {len(jobs):,} jobs", flush=True)
        result = simulate(*arrays, mode, 980, budget * 1000., initial_alpha, norm.ppf(1 - alpha), prior,
                          boundary, last_arrival, int(replay != "phase"), name != "SCAR-NOAGE", risk_target)
        starts, trace, stats, launches, diag, hist = result
        elapsed = time.time() - started
        audit = independent_audit(starts, jobs)
        counts, independent_peak, independent_nodes = reconstruct_grid(
            starts, arrays[1], arrays[3], arrays[7], arrays[8], power,
            budget * 1000., boundary, last_arrival, int(replay != "phase"))
        assert np.array_equal(counts[:, 0], stats[:, 8]), (counts, stats[:, 8:])
        assert np.array_equal(counts[:, 1], stats[:, 9]), (counts, stats[:, 8:])
        audit["independent_grid_risk_identical"] = True
        audit["peak_power_on_independent_20s_grid_w"] = float(independent_peak)
        audit["peak_nodes_on_independent_20s_grid"] = int(independent_nodes)
        audits[tag] = audit
        schedule = jobs[["source_row", "job_id", "role", "submit_time", "num_nodes_req", "run_time",
                         "power_mean_w", "pred_mean_w", "pred_sigma_w", "power_length", "sample_duration_ratio"]].copy()
        schedule["start_s"] = starts
        schedule["finish_s"] = starts + jobs.run_time.to_numpy()
        schedule["wait_s"] = starts - jobs.arrival_s.to_numpy()
        schedule.to_parquet(schedule_dir / f"{tag}.parquet", index=False)
        np.savez_compressed(trace_dir / f"{tag}.npz", values=trace, columns=TRACE_COLUMNS, hist=hist)
        new_rows = metric_rows(name, budget * 1000., alpha, starts, jobs, stats, launches, diag, elapsed, replay)
        rows.extend(new_rows)
        pd.DataFrame(rows).to_csv(metrics_path, index=False)
        audit_path.write_text(json.dumps(audits, indent=2), encoding="utf-8")
        print("test", {k: new_rows[1][k] for k in ("mean_wait_s", "risk_active", "peak_power_kw", "node_utilization")},
              "seconds", round(elapsed, 2), "independent nodes", audit["peak_nodes_independent"], flush=True)
    if not args.extra:
        choices = select_configs(pd.DataFrame(rows))
        choices.to_csv(ROOT / "results" / "validation_choices.csv", index=False)
        test_rows = pd.DataFrame(rows)
        selected = choices[choices.feasible_on_calibration].merge(
            test_rows[(test_rows.role == "test") & (test_rows.replay == "phase")],
            on=["budget_kw", "method", "alpha"], how="left")
        selected.to_csv(ROOT / "results" / "validation_selected_test.csv", index=False)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
