"""Paired 7-day moving-block bootstrap for the primary Table 2 policies."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import itertools
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

HERE = Path(__file__).resolve().parent
DEST = HERE.parent
ROOT = DEST.parent
sys.path.insert(0, str(DEST / "code"))
sys.path.insert(0, str(ROOT / "code"))

import run_batch as rb
import run_external_baselines as ext
import tune_external_baselines as tune
from independent_power import grid_power, reconstruct_grid
from paper_config import EASY_MARGINS, KS_MULTIPLIERS

OUT = DEST / "results" / "uncertainty_table2_7day"
OLD = ROOT / "calibration" / "results_final"

METHODS = (
    "OCR-BF",
    "DPB-BF",
    "MIR-BF",
    "GLOBAL-RC20",
    "SCAR-RC20",
    "KS-Stretch",
    "EASY-Fixed",
)
BUDGETS = (350, 500, 650)
TARGETS = (0.01, 0.02, 0.05)
BLOCK_S = 7 * 86400.0
CAPACITY = 980
TEST_BOUNDARY = (rb.TEST - rb.EPOCH).total_seconds()
PROPOSED_NAME = "OCR-BF"

_BASE_JOBS = None
_POWER = None
_KS_Z = None
_EASY_P = None


def data_arrays(jobs):
    return [
        jobs.arrival_s.to_numpy(float),
        jobs.run_time.to_numpy(float),
        np.maximum(jobs.time_limit.to_numpy(float) * 60, 1.0),
        jobs.num_nodes_req.to_numpy(np.int64),
        jobs.pred_mean_w.to_numpy(float),
        jobs.pred_sigma_w.to_numpy(float),
        jobs.low_power_flag.to_numpy(np.int64),
        jobs.power_offset.to_numpy(np.int64),
        jobs.power_length.to_numpy(np.int64),
        _POWER,
    ]


def load_frozen_external_parameters():
    return KS_MULTIPLIERS, EASY_MARGINS


def initialize_worker():
    global _BASE_JOBS, _POWER, _KS_Z, _EASY_P
    jobs = pd.read_parquet(ROOT / "data" / "predictions.parquet")
    jobs = jobs[jobs.submit_time >= rb.EPOCH].reset_index(drop=True)
    jobs["arrival_s"] = (jobs.submit_time - rb.EPOCH).dt.total_seconds()
    _BASE_JOBS = jobs
    _POWER = np.memmap(ROOT / "data" / "power.f32", mode="r", dtype=np.float32)
    _KS_Z, _EASY_P = load_frozen_external_parameters()


def resampled_jobs(block_starts):
    source = _BASE_JOBS
    cal = source[source.role.eq("calibration")].copy()
    test = source[source.role.eq("test")].copy()
    source_rel = test.arrival_s.to_numpy(float) - TEST_BOUNDARY
    source_span = float(source_rel.max())

    pieces = [cal]
    for block_no, source_start in enumerate(block_starts):
        destination_start = TEST_BOUNDARY + block_no * BLOCK_S
        destination_width = min(BLOCK_S, source_span - block_no * BLOCK_S)
        mask = (source_rel >= source_start) & (
            source_rel < source_start + destination_width
        )
        piece = test.loc[mask].copy()
        relative = piece.arrival_s.to_numpy(float) - TEST_BOUNDARY - source_start
        piece["arrival_s"] = destination_start + relative
        pieces.append(piece)

    jobs = pd.concat(pieces, ignore_index=True)
    jobs = jobs.sort_values("arrival_s", kind="stable").reset_index(drop=True)
    jobs["role"] = np.where(jobs.arrival_s < TEST_BOUNDARY, "calibration", "test")
    return jobs


def sample_block_starts(seed):
    rng = np.random.default_rng(seed)
    all_jobs = _BASE_JOBS
    test = all_jobs[all_jobs.role.eq("test")]
    span = float(test.arrival_s.max() - TEST_BOUNDARY)
    n_blocks = int(math.ceil(span / BLOCK_S))
    max_start = span - BLOCK_S
    if max_start < 0:
        raise ValueError("Test period is shorter than one bootstrap block.")
    starts = rng.uniform(0.0, max_start, size=n_blocks)
    return starts.tolist()


def nonoverlap_window_jobs(window_index, window_count):
    source = _BASE_JOBS
    cal = source[source.role.eq("calibration")].copy()
    test = source[source.role.eq("test")].copy()
    relative = test.arrival_s.to_numpy(float) - TEST_BOUNDARY
    span = float(relative.max())
    width = span / window_count
    low = window_index * width
    high = (window_index + 1) * width
    if window_index == window_count - 1:
        mask = (relative >= low) & (relative <= high + 1e-8)
    else:
        mask = (relative >= low) & (relative < high)
    piece = test.loc[mask].copy()
    piece["arrival_s"] = (
        TEST_BOUNDARY + piece.arrival_s.to_numpy(float) - TEST_BOUNDARY - low
    )
    jobs = pd.concat([cal, piece], ignore_index=True)
    jobs = jobs.sort_values("arrival_s", kind="stable").reset_index(drop=True)
    jobs["role"] = np.where(jobs.arrival_s < TEST_BOUNDARY, "calibration", "test")
    return jobs, low, high


def primary_method_replay(method, budget, target, jobs, arrays):
    code_name = PROPOSED_NAME if method == "OCR-BF" else method
    result, _ = rb.invoke(code_name, jobs, arrays, budget, target, replay=0, search_budget=256)
    starts, stats = result[0], result[2]
    region_counts = stats[1:, 8:10].sum(axis=0)
    return starts, int(region_counts[0]), int(region_counts[1])


def external_method_replay(method, budget, target, jobs, arrays):
    if method == "KS-Stretch":
        z = _KS_Z[(budget, target)]
        starts = ext.stretch_schedule(
            *arrays[:6], budget * 1000.0, CAPACITY, z
        )
    elif method == "EASY-Fixed":
        p = _EASY_P[(budget, target)]
        allowance = budget * 1000.0 / (1.0 + p)
        starts = tune.easy_schedule(
            *arrays[:5], allowance, 64, False
        )
    else:
        raise ValueError(method)

    counts, _, _ = reconstruct_grid(
        starts, arrays[1], arrays[3], arrays[7], arrays[8], arrays[9],
        budget * 1000.0, TEST_BOUNDARY, float(jobs.arrival_s.max()), 0,
    )
    region_counts = counts[1:, :].sum(axis=0)
    return starts, int(region_counts[0]), int(region_counts[1])


def replay_one(method, budget, target, jobs):
    arrays = data_arrays(jobs)
    if method in ("KS-Stretch", "EASY-Fixed"):
        starts, active, exceed = external_method_replay(
            method, budget, target, jobs, arrays
        )
    else:
        starts, active, exceed = primary_method_replay(
            method, budget, target, jobs, arrays
        )

    test_mask = jobs.role.eq("test").to_numpy()
    waits = starts[test_mask] - arrays[0][test_mask]
    runtime = arrays[1][test_mask]
    if len(waits) == 0 or not np.isfinite(starts).all():
        raise AssertionError("A resampled replay did not start every job.")
    return {
        "method": method,
        "budget_kw": budget,
        "target": target,
        "test_jobs": int(test_mask.sum()),
        "mean_wait_h": float(waits.mean() / 3600.0),
        "mean_bounded_slowdown": float(
            np.mean((waits + runtime) / np.maximum(runtime, 60.0))
        ),
        "R_K": float(exceed / active) if active else np.nan,
        "active_readings": active,
        "exceedances": exceed,
    }


def run_task(task):
    replicate, block_starts, method, budget, target = task
    jobs = resampled_jobs(block_starts)
    row = replay_one(method, budget, target, jobs)
    row["replicate"] = replicate
    return row


def point_replay_validation():
    jobs = _BASE_JOBS.copy()
    rows = []
    for budget in BUDGETS:
        for target in TARGETS:
            for method in METHODS:
                row = replay_one(method, budget, target, jobs)
                row["method"] = method
                row["replicate"] = -1
                rows.append(row)
                print(
                    "POINT", budget, target, method,
                    f"wait={row['mean_wait_h']:.5f}",
                    f"slow={row['mean_bounded_slowdown']:.5f}",
                    f"risk={100 * row['R_K']:.5f}%",
                    flush=True,
                )
    return pd.DataFrame(rows)


def percentile_ci(values):
    return np.quantile(np.asarray(values, dtype=float), [0.025, 0.975])


def mean_t_ci(values):
    values = np.asarray(values, dtype=float)
    n = len(values)
    mean = float(np.mean(values))
    if n < 2:
        return mean, np.nan, np.nan
    half = float(student_t.ppf(0.975, n - 1) * np.std(values, ddof=1) / np.sqrt(n))
    return mean, mean - half, mean + half


def exact_paired_signflip_p(values):
    values = np.asarray(values, dtype=float)
    observed = abs(float(values.mean()))
    n = len(values)
    if n == 0:
        return np.nan
    null_means = []
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        null_means.append(abs(float(np.mean(values * np.asarray(signs)))))
    return float(np.mean(np.asarray(null_means) >= observed - 1e-15))


def run_window_task(task):
    window, window_count, method, budget, target = task
    jobs, low, high = nonoverlap_window_jobs(window, window_count)
    row = replay_one(method, budget, target, jobs)
    row.update({
        "window": window,
        "window_count": window_count,
        "source_window_start_s": low,
        "source_window_end_s": high,
    })
    return row


def summarize_windows(raw, point):
    rows = []
    for (method, budget, target), group in raw.groupby(
        ["method", "budget_kw", "target"], sort=False
    ):
        row = {
            "method": method,
            "budget_kw": int(budget),
            "target": float(target),
            "windows": int(group.window.nunique()),
            "risk_feasible_windows": int((group.R_K <= target + 1e-12).sum()),
        }
        for metric in ("mean_wait_h", "mean_bounded_slowdown", "R_K"):
            mean, low, high = mean_t_ci(group[metric])
            row[f"{metric}_window_mean"] = mean
            row[f"{metric}_ci95_low"] = low
            row[f"{metric}_ci95_high"] = high
        rows.append(row)
    ci = pd.DataFrame(rows)

    point_lookup = {
        (r.method, int(r.budget_kw), float(r.target)): r
        for r in point.itertuples(index=False)
    }
    comparisons = []
    for budget in BUDGETS:
        for target in TARGETS:
            ocr = raw[
                raw.method.eq("OCR-BF")
                & raw.budget_kw.eq(budget)
                & np.isclose(raw.target, target)
            ].set_index("window")
            ocr_point = point_lookup[("OCR-BF", budget, target)]
            for baseline in METHODS:
                if baseline == "OCR-BF":
                    continue
                base = raw[
                    raw.method.eq(baseline)
                    & raw.budget_kw.eq(budget)
                    & np.isclose(raw.target, target)
                ].set_index("window")
                paired = ocr.join(
                    base, lsuffix="_ocr", rsuffix="_baseline", how="inner"
                )
                baseline_point = point_lookup[(baseline, budget, target)]
                record = {
                    "budget_kw": budget,
                    "target": target,
                    "baseline": baseline,
                    "paired_windows": int(len(paired)),
                    "jointly_feasible_in_full_table2": bool(
                        ocr_point.R_K <= target + 1e-12
                        and baseline_point.R_K <= target + 1e-12
                    ),
                }
                for metric in ("mean_wait_h", "mean_bounded_slowdown", "R_K"):
                    delta = (
                        paired[f"{metric}_ocr"].to_numpy(float)
                        - paired[f"{metric}_baseline"].to_numpy(float)
                    )
                    mean, low, high = mean_t_ci(delta)
                    record[f"{metric}_ocr_minus_baseline_window_mean"] = mean
                    record[f"{metric}_paired_ci95_low"] = low
                    record[f"{metric}_paired_ci95_high"] = high
                    record[f"{metric}_paired_exact_p"] = exact_paired_signflip_p(delta)
                wait_gain = 100.0 * (
                    1.0
                    - paired["mean_wait_h_ocr"].to_numpy(float)
                    / paired["mean_wait_h_baseline"].to_numpy(float)
                )
                slow_gain = 100.0 * (
                    1.0
                    - paired["mean_bounded_slowdown_ocr"].to_numpy(float)
                    / paired["mean_bounded_slowdown_baseline"].to_numpy(float)
                )
                wmean, wlow, whigh = mean_t_ci(wait_gain)
                smean, slow, shigh = mean_t_ci(slow_gain)
                record.update({
                    "wait_reduction_window_mean_pct": wmean,
                    "wait_reduction_ci95_low_pct": wlow,
                    "wait_reduction_ci95_high_pct": whigh,
                    "slowdown_reduction_window_mean_pct": smean,
                    "slowdown_reduction_ci95_low_pct": slow,
                    "slowdown_reduction_ci95_high_pct": shigh,
                    "full_table2_wait_reduction_pct": float(
                        100.0 * (
                            1.0 - ocr_point.mean_wait_h / baseline_point.mean_wait_h
                        )
                    ),
                    "full_table2_slowdown_reduction_pct": float(
                        100.0 * (
                            1.0
                            - ocr_point.mean_bounded_slowdown
                            / baseline_point.mean_bounded_slowdown
                        )
                    ),
                })
                comparisons.append(record)
    return ci, pd.DataFrame(comparisons)


def run_nonoverlap_windows(point, window_count, workers):
    window_out = OUT / "nonoverlap_windows"
    window_out.mkdir(parents=True, exist_ok=True)
    raw_path = window_out / "window_raw.csv"
    existing = pd.read_csv(raw_path) if raw_path.exists() else pd.DataFrame()
    done = set()
    if not existing.empty:
        done = set(zip(
            existing.window.astype(int),
            existing.method,
            existing.budget_kw.astype(int),
            existing.target.astype(float),
        ))
    tasks = [
        (window, window_count, method, budget, target)
        for window in range(window_count)
        for method in METHODS
        for budget in BUDGETS
        for target in TARGETS
        if (window, method, budget, target) not in done
    ]
    rows = existing.to_dict("records") if not existing.empty else []
    print(
        f"WINDOW RUNS tasks={len(tasks)} workers={workers} windows={window_count}",
        flush=True,
    )
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize_worker) as pool:
        futures = [pool.submit(run_window_task, task) for task in tasks]
        for number, future in enumerate(as_completed(futures), 1):
            rows.append(future.result())
            if number % 25 == 0 or number == len(futures):
                pd.DataFrame(rows).to_csv(raw_path, index=False)
                print(
                    f"WINDOW PROGRESS {number}/{len(futures)} "
                    f"elapsed_min={(time.perf_counter() - started) / 60:.1f}",
                    flush=True,
                )
    raw = pd.DataFrame(rows)
    raw.to_csv(raw_path, index=False)
    expected = window_count * len(METHODS) * len(BUDGETS) * len(TARGETS)
    if len(raw) != expected:
        raise AssertionError(f"Expected {expected} window rows, found {len(raw)}")
    ci, paired = summarize_windows(raw, point)
    ci.to_csv(window_out / "metric_confidence_intervals.csv", index=False)
    paired.to_csv(window_out / "paired_comparisons.csv", index=False)
    with pd.ExcelWriter(window_out / "Table2_window_uncertainty.xlsx") as writer:
        ci.to_excel(writer, sheet_name="Window CIs", index=False)
        paired.to_excel(writer, sheet_name="Paired tests", index=False)
        raw.to_excel(writer, sheet_name="Window runs", index=False)
    design = {
        "experiment": "Table 2 non-overlapping test-window replay",
        "windows": window_count,
        "window_definition": (
            "Equal-duration, non-overlapping partitions spanning the full "
            "original test-arrival interval."
        ),
        "each_window_replay": (
            "Retains the complete July calibration arrivals, then replays only "
            "the test jobs in that window, shifted to the test boundary; all "
            "queued jobs drain before scoring."
        ),
        "same_window_for_all_policies": True,
        "policies": list(METHODS),
        "budgets_kw": list(BUDGETS),
        "risk_targets": list(TARGETS),
        "confidence_interval": (
            "Two-sided 95% t interval across non-overlapping window estimates; "
            "paired differences use the same window."
        ),
        "paired_test": (
            "Two-sided exact paired sign-flip permutation test over the "
            "window-level OCR-BF minus baseline differences."
        ),
        "risk_feasibility": (
            "Full-test Table 2 point estimate remains the primary feasibility "
            "decision; window-level feasibility counts are descriptive."
        ),
        "arrival_time_perturbation": False,
        "paper_modified": False,
    }
    (window_out / "design.json").write_text(
        json.dumps(design, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        paired[
            [
                "budget_kw", "target", "baseline",
                "jointly_feasible_in_full_table2",
                "wait_reduction_window_mean_pct",
                "wait_reduction_ci95_low_pct",
                "wait_reduction_ci95_high_pct",
                "mean_wait_h_paired_exact_p",
            ]
        ].to_string(index=False),
        flush=True,
    )
    print("WINDOW OUTPUT", window_out, flush=True)


def fullstream_window_statistics(window_count):
    jobs = _BASE_JOBS.copy()
    arrays = data_arrays(jobs)
    test_mask = jobs.role.eq("test").to_numpy()
    test_span = float(arrays[0][test_mask].max() - TEST_BOUNDARY)
    width = test_span / window_count
    test_arrival = arrays[0][test_mask] - TEST_BOUNDARY
    test_runtime = arrays[1][test_mask]
    job_window = np.minimum(
        np.floor(np.maximum(test_arrival, 0.0) / width).astype(int),
        window_count - 1,
    )
    full_rows = []
    point_rows = []
    for budget in BUDGETS:
        for target in TARGETS:
            for method in METHODS:
                print("FULL STREAM", budget, target, method, flush=True)
                if method in ("KS-Stretch", "EASY-Fixed"):
                    starts, _, _ = external_method_replay(
                        method, budget, target, jobs, arrays
                    )
                else:
                    starts, _, _ = primary_method_replay(
                        method, budget, target, jobs, arrays
                    )

                waits = starts[test_mask] - arrays[0][test_mask]
                slowdowns = (
                    waits + test_runtime
                ) / np.maximum(test_runtime, 60.0)
                wait_sum = np.bincount(
                    job_window, weights=waits, minlength=window_count
                )
                slowdown_sum = np.bincount(
                    job_window, weights=slowdowns, minlength=window_count
                )
                job_count = np.bincount(job_window, minlength=window_count)

                power_grid, nodes_grid = grid_power(
                    starts, arrays[1], arrays[3], arrays[7], arrays[8], arrays[9], 0
                )
                tick = np.arange(len(power_grid), dtype=np.int64)
                tick_time = tick.astype(float) * 20.0
                risk_mask = (tick_time >= TEST_BOUNDARY) & (nodes_grid > 0)
                risk_window = np.minimum(
                    np.floor(
                        np.maximum(tick_time[risk_mask] - TEST_BOUNDARY, 0.0) / width
                    ).astype(int),
                    window_count - 1,
                )
                active = np.bincount(risk_window, minlength=window_count)
                exceed = np.bincount(
                    risk_window,
                    weights=(power_grid[risk_mask] > budget * 1000.0).astype(int),
                    minlength=window_count,
                ).astype(np.int64)
                exceed = exceed.astype(float)
                for window in range(window_count):
                    full_rows.append({
                        "method": method,
                        "budget_kw": budget,
                        "target": target,
                        "window": window,
                        "window_start_s": window * width,
                        "window_end_s": (window + 1) * width,
                        "test_jobs": int(job_count[window]),
                        "wait_sum_s": float(wait_sum[window]),
                        "slowdown_sum": float(slowdown_sum[window]),
                        "active_readings": int(active[window]),
                        "exceedances": int(exceed[window]),
                    })
                point_rows.append({
                    "method": method,
                    "budget_kw": budget,
                    "target": target,
                    "mean_wait_h": float(wait_sum.sum() / job_count.sum() / 3600.0),
                    "mean_bounded_slowdown": float(slowdown_sum.sum() / job_count.sum()),
                    "R_K": float(exceed.sum() / active.sum()),
                })
    return pd.DataFrame(full_rows), pd.DataFrame(point_rows)


def block_bootstrap_summary(window_stats, point, replicates, seed):
    rng = np.random.default_rng(seed)
    n_windows = int(window_stats.window.nunique())
    draws = rng.integers(0, n_windows, size=(replicates, n_windows))
    policy_draws = {}
    summary_rows = []
    for key, group in window_stats.groupby(
        ["method", "budget_kw", "target"], sort=False
    ):
        group = group.sort_values("window")
        job_count = group.test_jobs.to_numpy(float)
        wait_sum = group.wait_sum_s.to_numpy(float)
        slow_sum = group.slowdown_sum.to_numpy(float)
        active = group.active_readings.to_numpy(float)
        exceed = group.exceedances.to_numpy(float)
        sampled_jobs = job_count[draws].sum(axis=1)
        wait = wait_sum[draws].sum(axis=1) / sampled_jobs / 3600.0
        slowdown = slow_sum[draws].sum(axis=1) / sampled_jobs
        risk = exceed[draws].sum(axis=1) / active[draws].sum(axis=1)
        policy_draws[key] = {
            "mean_wait_h": wait,
            "mean_bounded_slowdown": slowdown,
            "R_K": risk,
        }
        observed = point[
            point.method.eq(key[0])
            & point.budget_kw.eq(key[1])
            & np.isclose(point.target, key[2])
        ].iloc[0]
        row = {
            "method": key[0],
            "budget_kw": int(key[1]),
            "target": float(key[2]),
            "bootstrap_replicates": replicates,
            "risk_feasible_bootstrap_fraction": float(
                np.mean(risk <= key[2] + 1e-12)
            ),
        }
        for metric, values in (
            ("mean_wait_h", wait),
            ("mean_bounded_slowdown", slowdown),
            ("R_K", risk),
        ):
            low, high = np.quantile(values, [0.025, 0.975])
            row[f"{metric}_point"] = float(getattr(observed, metric))
            row[f"{metric}_ci95_low"] = float(low)
            row[f"{metric}_ci95_high"] = float(high)
        summary_rows.append(row)

    point_lookup = {
        (r.method, int(r.budget_kw), float(r.target)): r
        for r in point.itertuples(index=False)
    }
    pair_rows = []
    for budget in BUDGETS:
        for target in TARGETS:
            ocr_key = ("OCR-BF", budget, target)
            ocr_point = point_lookup[ocr_key]
            ocr_values = policy_draws[ocr_key]
            for baseline in METHODS:
                if baseline == "OCR-BF":
                    continue
                base_key = (baseline, budget, target)
                base_point = point_lookup[base_key]
                base_values = policy_draws[base_key]
                row = {
                    "budget_kw": budget,
                    "target": target,
                    "baseline": baseline,
                    "jointly_feasible_in_full_table2": bool(
                        ocr_point.R_K <= target + 1e-12
                        and base_point.R_K <= target + 1e-12
                    ),
                    "paired_block_bootstrap_replicates": replicates,
                }
                for metric in ("mean_wait_h", "mean_bounded_slowdown", "R_K"):
                    delta = ocr_values[metric] - base_values[metric]
                    low, high = np.quantile(delta, [0.025, 0.975])
                    observed_delta = float(
                        getattr(ocr_point, metric) - getattr(base_point, metric)
                    )
                    centered = delta - delta.mean()
                    p = (1 + np.count_nonzero(
                        np.abs(centered) >= abs(observed_delta)
                    )) / (replicates + 1)
                    row[f"{metric}_point_ocr_minus_baseline"] = observed_delta
                    row[f"{metric}_paired_ci95_low"] = float(low)
                    row[f"{metric}_paired_ci95_high"] = float(high)
                    row[f"{metric}_paired_bootstrap_p"] = float(p)
                wait_gain = 100.0 * (
                    1.0
                    - ocr_values["mean_wait_h"] / base_values["mean_wait_h"]
                )
                slow_gain = 100.0 * (
                    1.0
                    - ocr_values["mean_bounded_slowdown"]
                    / base_values["mean_bounded_slowdown"]
                )
                wlow, whigh = np.quantile(wait_gain, [0.025, 0.975])
                slow, shigh = np.quantile(slow_gain, [0.025, 0.975])
                row.update({
                    "wait_reduction_point_pct": float(
                        100.0 * (1.0 - ocr_point.mean_wait_h / base_point.mean_wait_h)
                    ),
                    "wait_reduction_ci95_low_pct": float(wlow),
                    "wait_reduction_ci95_high_pct": float(whigh),
                    "slowdown_reduction_point_pct": float(
                        100.0 * (
                            1.0
                            - ocr_point.mean_bounded_slowdown
                            / base_point.mean_bounded_slowdown
                        )
                    ),
                    "slowdown_reduction_ci95_low_pct": float(slow),
                    "slowdown_reduction_ci95_high_pct": float(shigh),
                })
                pair_rows.append(row)
    paired = pd.DataFrame(pair_rows)
    feasible_mask = paired.jointly_feasible_in_full_table2
    for metric in ("mean_wait_h", "mean_bounded_slowdown", "R_K"):
        p_col = f"{metric}_paired_bootstrap_p"
        adjusted_col = f"{metric}_paired_bootstrap_p_holm"
        paired[adjusted_col] = np.nan
        indices = paired.index[feasible_mask]
        values = paired.loc[indices, p_col].to_numpy(float)
        order = np.argsort(values)
        adjusted_sorted = np.maximum.accumulate(
            np.minimum(1.0, (len(values) - np.arange(len(values))) * values[order])
        )
        adjusted = np.empty(len(values), dtype=float)
        adjusted[order] = adjusted_sorted
        paired.loc[indices, adjusted_col] = adjusted
    return pd.DataFrame(summary_rows), paired


def run_fullstream_block_bootstrap(point, window_count, replicates, seed):
    output = OUT / "fullstream_block_bootstrap"
    output.mkdir(parents=True, exist_ok=True)
    window_stats, replay_points = fullstream_window_statistics(window_count)
    point_compare = point.merge(
        replay_points,
        on=["method", "budget_kw", "target"],
        suffixes=("_validated", "_window_sums"),
        validate="one_to_one",
    )
    for metric in ("mean_wait_h", "mean_bounded_slowdown", "R_K"):
        if not np.allclose(
            point_compare[f"{metric}_validated"],
            point_compare[f"{metric}_window_sums"],
            rtol=1e-9,
            atol=1e-10,
        ):
            raise AssertionError(f"Window sufficient statistics do not reproduce {metric}.")
    window_stats.to_csv(output / "window_sufficient_statistics.csv", index=False)
    summary, paired = block_bootstrap_summary(
        window_stats, point, replicates, seed
    )
    summary.to_csv(output / "metric_confidence_intervals.csv", index=False)
    paired.to_csv(output / "paired_comparisons.csv", index=False)
    with pd.ExcelWriter(output / "Table2_block_bootstrap_uncertainty.xlsx") as writer:
        summary.to_excel(writer, sheet_name="Metric CIs", index=False)
        paired.to_excel(writer, sheet_name="Paired tests", index=False)
        window_stats.to_excel(writer, sheet_name="Window sufficient stats", index=False)
    design = {
        "experiment": "Table 2 paired non-overlapping time-block bootstrap",
        "source_replays": (
            "Full, continuous calibration-plus-test replay for every Table 2 policy, "
            "budget, and target."
        ),
        "time_blocks": window_count,
        "block_partition": (
            "Equal-duration, non-overlapping blocks spanning the full test-arrival "
            "interval; post-last-arrival drain readings are assigned to the last block."
        ),
        "resampling": (
            "Resample the same block indices jointly for all policies; recompute "
            "job-weighted mean waiting, job-weighted mean bounded slowdown, and "
            "pooled active-reading R_K from block sufficient statistics."
        ),
        "bootstrap_replicates": replicates,
        "seed": seed,
        "CI": "Percentile 95% paired block-bootstrap interval.",
        "paired_test": (
            "Two-sided centered paired-bootstrap test using OCR-BF minus baseline "
            "differences; raw p-values are reported."
        ),
        "full_replay_point_estimates_reproduced": True,
        "arrival_time_perturbation": False,
        "paper_modified": False,
    }
    (output / "design.json").write_text(
        json.dumps(design, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        paired[
            [
                "budget_kw", "target", "baseline",
                "jointly_feasible_in_full_table2",
                "wait_reduction_point_pct",
                "wait_reduction_ci95_low_pct",
                "wait_reduction_ci95_high_pct",
                "mean_wait_h_paired_bootstrap_p",
            ]
        ].to_string(index=False),
        flush=True,
    )
    print("FULLSTREAM BOOTSTRAP OUTPUT", output, flush=True)


def paired_summary(raw, point):
    boot = raw[raw.replicate >= 0]
    point_lookup = {
        (r.method, int(r.budget_kw), float(r.target)): r
        for r in point.itertuples(index=False)
    }
    rows = []
    for (method, budget, target), group in boot.groupby(
        ["method", "budget_kw", "target"], sort=False
    ):
        observed = point_lookup[(method, int(budget), float(target))]
        record = {
            "method": method,
            "budget_kw": int(budget),
            "target": float(target),
            "bootstrap_replicates": int(group.replicate.nunique()),
        }
        for metric in ("mean_wait_h", "mean_bounded_slowdown", "R_K"):
            lo, hi = percentile_ci(group[metric].dropna())
            record[f"{metric}_point"] = float(getattr(observed, metric))
            record[f"{metric}_ci95_low"] = float(lo)
            record[f"{metric}_ci95_high"] = float(hi)
        rows.append(record)
    ci = pd.DataFrame(rows)

    comparisons = []
    for budget in BUDGETS:
        for target in TARGETS:
            ocr_point = point_lookup[("OCR-BF", budget, target)]
            ocr_boot = boot[
                boot.method.eq("OCR-BF")
                & boot.budget_kw.eq(budget)
                & np.isclose(boot.target, target)
            ].set_index("replicate")
            for baseline in METHODS:
                if baseline == "OCR-BF":
                    continue
                base_point = point_lookup[(baseline, budget, target)]
                base_boot = boot[
                    boot.method.eq(baseline)
                    & boot.budget_kw.eq(budget)
                    & np.isclose(boot.target, target)
                ].set_index("replicate")
                paired = ocr_boot[
                    ["mean_wait_h", "mean_bounded_slowdown", "R_K"]
                ].join(
                    base_boot[["mean_wait_h", "mean_bounded_slowdown", "R_K"]],
                    lsuffix="_ocr", rsuffix="_base", how="inner",
                )
                row = {
                    "budget_kw": budget,
                    "target": target,
                    "baseline": baseline,
                    "ocr_point_risk_feasible": bool(ocr_point.R_K <= target + 1e-12),
                    "baseline_point_risk_feasible": bool(base_point.R_K <= target + 1e-12),
                    "jointly_feasible_in_primary_replay": bool(
                        ocr_point.R_K <= target + 1e-12
                        and base_point.R_K <= target + 1e-12
                    ),
                }
                for metric in ("mean_wait_h", "mean_bounded_slowdown", "R_K"):
                    delta = paired[f"{metric}_ocr"] - paired[f"{metric}_base"]
                    observed_delta = float(
                        getattr(ocr_point, metric) - getattr(base_point, metric)
                    )
                    lo, hi = percentile_ci(delta)
                    centered = delta.to_numpy(float) - float(delta.mean())
                    p = (1 + np.count_nonzero(
                        np.abs(centered) >= abs(observed_delta)
                    )) / (len(centered) + 1)
                    row[f"{metric}_ocr_minus_baseline"] = observed_delta
                    row[f"{metric}_paired_ci95_low"] = float(lo)
                    row[f"{metric}_paired_ci95_high"] = float(hi)
                    row[f"{metric}_paired_bootstrap_p"] = float(p)
                wait_base = paired["mean_wait_h_base"].to_numpy(float)
                wait_ocr = paired["mean_wait_h_ocr"].to_numpy(float)
                slow_base = paired["mean_bounded_slowdown_base"].to_numpy(float)
                slow_ocr = paired["mean_bounded_slowdown_ocr"].to_numpy(float)
                wait_gain = 100.0 * (1.0 - wait_ocr / wait_base)
                slow_gain = 100.0 * (1.0 - slow_ocr / slow_base)
                wlo, whi = percentile_ci(wait_gain)
                slo, shi = percentile_ci(slow_gain)
                row.update({
                    "wait_reduction_point_pct": float(
                        100.0 * (1.0 - ocr_point.mean_wait_h / base_point.mean_wait_h)
                    ),
                    "wait_reduction_ci95_low_pct": float(wlo),
                    "wait_reduction_ci95_high_pct": float(whi),
                    "slowdown_reduction_point_pct": float(
                        100.0 * (
                            1.0 - ocr_point.mean_bounded_slowdown
                            / base_point.mean_bounded_slowdown
                        )
                    ),
                    "slowdown_reduction_ci95_low_pct": float(slo),
                    "slowdown_reduction_ci95_high_pct": float(shi),
                    "paired_runs": int(len(paired)),
                })
                comparisons.append(row)
    return ci, pd.DataFrame(comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=200)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--validate-only", action="store_true",
                        help="Rerun the original Table 2 cells, then stop.")
    parser.add_argument("--nonoverlap-windows", type=int, default=0,
                        help="Run paired replays on this many disjoint test windows.")
    parser.add_argument("--fullstream-block-bootstrap", action="store_true",
                        help="Bootstrap blocks from complete continuous primary replays.")
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--max-tasks", type=int, default=0,
                        help="Optional smoke-test cap; zero runs the complete design.")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    initialize_worker()

    design = {
        "experiment": "paired 7-day moving-block bootstrap for Table 2",
        "resampling_unit": "contiguous 7-day test-arrival blocks sampled with replacement",
        "replay": "complete closed-loop replay; July calibration stream retained unchanged",
        "block_join": "test blocks concatenated chronologically to the original test duration",
        "same_blocks_for_all_policies": True,
        "policies": list(METHODS),
        "budgets_kw": list(BUDGETS),
        "risk_targets": list(TARGETS),
        "replicates": args.replicates,
        "seed": args.seed,
        "block_seconds": BLOCK_S,
        "test_boundary_utc": str(rb.TEST),
        "test_jobs_original": int(_BASE_JOBS.role.eq("test").sum()),
        "ci": "percentile 95% moving-block bootstrap interval",
        "paired_test": (
            "two-sided centered paired-bootstrap test of OCR-BF minus baseline; "
            "bootstrap distribution centered by its mean"
        ),
        "risk_feasibility_rule": "point estimate R_K <= target; CI crossing reported separately",
        "arrival_time_perturbation": False,
        "paper_modified": False,
    }
    (OUT / "design.json").write_text(
        json.dumps(design, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if args.max_tasks:
        starts = sample_block_starts(args.seed)
        smoke = run_task((0, starts, "OCR-BF", 500, 0.02))
        (OUT / "smoke_result.json").write_text(
            json.dumps(smoke, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("SMOKE", json.dumps(smoke, ensure_ascii=False), flush=True)
        return

    point_path = OUT / "point_replay_validation.csv"
    if point_path.exists() and args.resume:
        point = pd.read_csv(point_path)
    else:
        point = point_replay_validation()
        point.to_csv(point_path, index=False)
    point.to_csv(OUT / "point_replay_validation.csv", index=False)
    if args.validate_only:
        print("VALIDATION COMPLETE", point_path, flush=True)
        return
    if args.fullstream_block_bootstrap:
        run_fullstream_block_bootstrap(
            point, args.nonoverlap_windows or 10, args.bootstrap_replicates, args.seed
        )
        return
    if args.nonoverlap_windows:
        run_nonoverlap_windows(point, args.nonoverlap_windows, args.workers)
        return

    block_plan = []
    for replicate in range(args.replicates):
        block_plan.append((replicate, sample_block_starts(args.seed + replicate)))
    pd.DataFrame([
        {"replicate": rep, "block_no": no, "source_start_s": start}
        for rep, starts in block_plan
        for no, start in enumerate(starts)
    ]).to_csv(OUT / "block_plan.csv", index=False)

    existing_path = OUT / "bootstrap_raw.csv"
    existing = pd.read_csv(existing_path) if args.resume and existing_path.exists() else pd.DataFrame()
    completed = set()
    if not existing.empty:
        completed = set(zip(
            existing.replicate.astype(int), existing.method,
            existing.budget_kw.astype(int), existing.target.astype(float),
        ))

    tasks = []
    for replicate, starts in block_plan:
        for method in METHODS:
            for budget in BUDGETS:
                for target in TARGETS:
                    key = (replicate, method, budget, target)
                    if key not in completed:
                        tasks.append((replicate, starts, method, budget, target))
    print(
        f"BOOTSTRAP tasks={len(tasks)} workers={args.workers} "
        f"replicates={args.replicates}",
        flush=True,
    )
    rows = existing.to_dict("records") if not existing.empty else []
    started = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=initialize_worker
    ) as pool:
        futures = [pool.submit(run_task, task) for task in tasks]
        for number, future in enumerate(as_completed(futures), 1):
            rows.append(future.result())
            if number % 25 == 0 or number == len(futures):
                pd.DataFrame(rows).to_csv(existing_path, index=False)
                print(
                    f"PROGRESS {number}/{len(futures)} "
                    f"rows={len(rows)} elapsed_h="
                    f"{(time.perf_counter() - started) / 3600:.2f}",
                    flush=True,
                )
    raw = pd.DataFrame(rows)
    raw.to_csv(existing_path, index=False)
    expected = args.replicates * len(METHODS) * len(BUDGETS) * len(TARGETS)
    if not args.max_tasks and len(raw) != expected:
        raise AssertionError(f"Expected {expected} bootstrap rows, found {len(raw)}")

    ci, paired = paired_summary(raw, point)
    ci.to_csv(OUT / "metric_confidence_intervals.csv", index=False)
    paired.to_csv(OUT / "paired_comparisons.csv", index=False)
    paired.to_excel(OUT / "Table2_uncertainty_results.xlsx", index=False)
    print("\nCI rows:", len(ci), "paired comparisons:", len(paired))
    print(
        paired[
            [
                "budget_kw", "target", "baseline", "jointly_feasible_in_primary_replay",
                "wait_reduction_point_pct", "wait_reduction_ci95_low_pct",
                "wait_reduction_ci95_high_pct", "mean_wait_h_paired_bootstrap_p",
            ]
        ].to_string(index=False),
        flush=True,
    )
    print("OUTPUT", OUT, flush=True)


if __name__ == "__main__":
    main()
