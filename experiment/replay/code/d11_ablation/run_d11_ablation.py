"""Run reward, search, and feedback ablations for Reviewer 1 D11."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[1]
ROOT = DEST.parent
sys.path[:0] = [str(HERE), str(DEST / "code"), str(ROOT / "code")]

from batch_simulator_d11 import simulate_batch
from independent_power import reconstruct_grid
from run_experiments import EPOCH, TEST, independent_audit, metric_rows

RESULTS = DEST / "results" / "d11_ablation"
CONFIG_PATH = ROOT / "calibration" / "results_final" / "frozen_config.json"
PREDICTIONS = ROOT / "data" / "predictions.parquet"
POWER = ROOT / "data" / "power.f32"
BUDGETS = (350, 500, 650)
TARGETS = (0.01, 0.02, 0.05)
CAPACITY = 980
SEARCH_BUDGET = 256
FIXED_PRICE_GRID = tuple(range(-400, 3001, 50))
TEST_BOUNDARY = (TEST - EPOCH).total_seconds()


def load_jobs(calibration_only=False, limit=None):
    jobs = pd.read_parquet(PREDICTIONS)
    jobs = jobs[jobs.submit_time >= EPOCH].reset_index(drop=True)
    if calibration_only:
        jobs = jobs[jobs.role == "calibration"].reset_index(drop=True)
    if limit is not None:
        jobs = jobs.iloc[:limit].copy()
    jobs["arrival_s"] = (jobs.submit_time - EPOCH).dt.total_seconds()
    power = np.memmap(POWER, mode="r", dtype=np.float32)
    arrays = [
        jobs.arrival_s.to_numpy(float),
        jobs.run_time.to_numpy(float),
        (jobs.time_limit.to_numpy(float) * 60).clip(1),
        jobs.num_nodes_req.to_numpy(np.int64),
        jobs.pred_mean_w.to_numpy(float),
        jobs.pred_sigma_w.to_numpy(float),
        jobs.low_power_flag.to_numpy(np.int64),
        jobs.power_offset.to_numpy(np.int64),
        jobs.power_length.to_numpy(np.int64),
        power,
    ]
    return jobs, arrays


def basic_metrics(starts, jobs, statistics, role):
    waits = starts - jobs.arrival_s.to_numpy(float)
    runtime = jobs.run_time.to_numpy(float)
    state = statistics[0]
    return {
        "jobs": int(len(jobs)),
        "mean_wait_s": float(np.mean(waits)),
        "mean_slowdown": float(np.mean((waits + runtime) / np.maximum(runtime, 60.))),
        "risk_grid20s": float(state[9] / max(state[8], 1.)),
        "grid_observations": int(state[8]),
        "grid_exceedances": int(state[9]),
        "role": role,
    }


def simulate_one(name, budget, target, jobs, arrays, gain, objective=6,
                 frozen=False, fixed_price=50., greedy_only=False):
    started = time.time()
    result = simulate_batch(
        *arrays,
        anchored=1,
        capacity=CAPACITY,
        cap=budget * 1000.,
        target=target,
        gain=gain,
        test_boundary=TEST_BOUNDARY,
        final_arrival=float(jobs.arrival_s.max()),
        replay_mode=0,
        frozen=frozen,
        initial_price=fixed_price,
        monitor_interval=20.,
        rank_runtime=jobs.pred_runtime_s.to_numpy(float),
        batch=True,
        objective=objective,
        adaptive=False,
        search_budget=SEARCH_BUDGET,
        exposure_mode=1,
        greedy_only=greedy_only,
    )
    elapsed = time.time() - started
    starts, trace, statistics, launches, diagnostic, account, solver_trace, solver_summary = result
    return {
        "starts": starts,
        "trace": trace,
        "statistics": statistics,
        "launches": launches,
        "diagnostic": diagnostic,
        "account": account,
        "solver_trace": solver_trace,
        "solver_summary": solver_summary,
        "elapsed": elapsed,
    }


def calibrate_fixed_prices(config, jobs, arrays):
    path = RESULTS / "fixed_margin_calibration.csv"
    cached = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(int(r["budget_kw"]), int(r["fixed_price"])) for r in cached}
    gain_by_budget = config["selected_gain"]["1"]
    total = len(BUDGETS) * len(FIXED_PRICE_GRID)
    count = len(done)
    for budget in BUDGETS:
        for price in FIXED_PRICE_GRID:
            key = (budget, price)
            if key in done:
                continue
            count += 1
            print(f"[margin calibration {count}/{total}] B={budget}, price={price}", flush=True)
            output = simulate_one(
                "OCR-StaticMargin-cal", budget, 0.01, jobs, arrays,
                gain_by_budget[str(budget)], frozen=True, fixed_price=float(price),
            )
            metrics = basic_metrics(output["starts"], jobs, output["statistics"], "calibration")
            cached.append({
                "budget_kw": budget,
                "fixed_price": price,
                "calibration_risk_grid20s": metrics["risk_grid20s"],
                "calibration_mean_wait_s": metrics["mean_wait_s"],
                "calibration_mean_slowdown": metrics["mean_slowdown"],
                "grid_observations": metrics["grid_observations"],
                "grid_exceedances": metrics["grid_exceedances"],
                "simulation_seconds": output["elapsed"],
            })
            pd.DataFrame(cached).to_csv(path, index=False)
    grid = pd.DataFrame(cached)
    selected = []
    for budget in BUDGETS:
        rows = grid[grid.budget_kw == budget]
        for target in TARGETS:
            feasible = rows[rows.calibration_risk_grid20s <= target + 1e-12]
            if feasible.empty:
                choice = rows.sort_values(
                    ["calibration_risk_grid20s", "calibration_mean_wait_s"]
                ).iloc[0]
                feasible_on_calibration = False
            else:
                choice = feasible.sort_values(
                    ["calibration_mean_wait_s", "calibration_mean_slowdown"]
                ).iloc[0]
                feasible_on_calibration = True
            selected.append({
                "budget_kw": budget,
                "alpha": target,
                "fixed_price": int(choice.fixed_price),
                "calibration_risk_grid20s": float(choice.calibration_risk_grid20s),
                "calibration_mean_wait_h": float(choice.calibration_mean_wait_s / 3600.),
                "calibration_mean_slowdown": float(choice.calibration_mean_slowdown),
                "calibration_feasible": feasible_on_calibration,
            })
    selected_df = pd.DataFrame(selected)
    selected_df.to_csv(RESULTS / "fixed_margin_selected.csv", index=False)
    return selected_df


def save_test_result(name, budget, target, output, jobs, arrays, gain,
                     fixed_price=None, force=False):
    tag = f"{name}_B{budget}_a{target:.2f}"
    run_dir = RESULTS / "runs"
    schedule_dir = RESULTS / "schedules"
    telemetry_dir = RESULTS / "telemetry"
    audit_dir = RESULTS / "audits"
    for folder in (run_dir, schedule_dir, telemetry_dir, audit_dir):
        folder.mkdir(parents=True, exist_ok=True)
    run_path = run_dir / f"{tag}.csv"
    audit_path = audit_dir / f"{tag}.json"
    if run_path.exists() and audit_path.exists() and not force:
        return pd.read_csv(run_path).iloc[0].to_dict()

    starts = output["starts"]
    audit = independent_audit(starts, jobs)
    counts, peak_power, _ = reconstruct_grid(
        starts, arrays[1], arrays[3], arrays[7], arrays[8], arrays[9],
        budget * 1000., TEST_BOUNDARY, float(jobs.arrival_s.max()), 0,
    )
    if not np.array_equal(counts, output["statistics"][:, 8:10]):
        raise AssertionError(f"Independent 20-s risk-grid mismatch: {tag}")
    rows = metric_rows(
        name, budget * 1000., target, starts, jobs,
        output["statistics"], output["launches"], output["diagnostic"],
        output["elapsed"], "phase",
    )
    row = next(item for item in rows if item["role"] == "test")
    row["risk_feasible"] = bool(row["risk_grid20s"] <= target + 1e-12)
    row["independent_peak_power_kw"] = peak_power / 1000.
    row["independent_grid_checked"] = True
    row["fixed_price_w_per_node"] = fixed_price
    row["controller_gain"] = gain
    row["objective_mode"] = "unit job reward" if name == "OCR-UnitReward" else "resource-time"
    row["greedy_only"] = name == "OCR-Greedy"
    if name == "OCR-StaticMargin":
        row["feedback_frozen"] = True

    schedule = jobs[
        ["source_row", "job_id", "role", "submit_time", "num_nodes_req",
         "run_time", "pred_mean_w", "power_mean_w"]
    ].copy()
    schedule["start_s"] = starts
    schedule["finish_s"] = starts + arrays[1]
    schedule["wait_s"] = starts - arrays[0]
    schedule.to_parquet(schedule_dir / f"{tag}.parquet", index=False)
    np.savez_compressed(
        telemetry_dir / f"{tag}.npz",
        values=output["trace"],
        solver_trace=output["solver_trace"],
        solver_summary=output["solver_summary"],
        account=output["account"],
    )
    audit.update({
        "method": name,
        "budget_kw": budget,
        "risk_target": target,
        "risk_grid20s": float(row["risk_grid20s"]),
        "independent_peak_power_kw": float(peak_power / 1000.),
        "independent_grid_checked": True,
        "solver_summary": output["solver_summary"].tolist(),
        "elapsed_seconds": output["elapsed"],
        "fixed_price_w_per_node": fixed_price,
    })
    run_path.write_text(pd.DataFrame([row]).to_csv(index=False), encoding="utf-8")
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(
        f"DONE {tag}: risk={100 * row['risk_grid20s']:.4f}% "
        f"wait={row['mean_wait_s'] / 3600:.3f}h "
        f"slowdown={row['mean_slowdown']:.4f} "
        f"time={output['elapsed']:.2f}s",
        flush=True,
    )
    return row


def noanchor_diagnostics():
    rows = []
    trace_dir = DEST / "results" / "full" / "telemetry"
    for method in ("OCR-BF", "OCR-NOANCHOR"):
        path = trace_dir / f"{method}_B650_a0.01_phase.npz"
        if not path.exists():
            continue
        with np.load(path, allow_pickle=False) as archive:
            values = archive["values"]
            columns = [str(x) for x in archive["columns"]]
        frame = pd.DataFrame(values, columns=columns)
        frame = frame[(frame["region"] == 1) & (frame["active_jobs"] > 0)]
        error = frame["pred_mean_w"] - frame["held_power_w"]
        for label, subset in (("all test readings", frame), ("exceedance readings", frame[frame.exceeded > 0])):
            if subset.empty:
                continue
            sub_error = subset["pred_mean_w"] - subset["held_power_w"]
            rows.append({
                "method": {
                    "OCR-BF": "OCR-BF",
                    "OCR-NOANCHOR": "OCR-NOANCHOR",
                }[method],
                "subset": label,
                "readings": int(len(subset)),
                "mean_predicted_minus_measured_kw": float(sub_error.mean() / 1000.),
                "median_predicted_minus_measured_kw": float(sub_error.median() / 1000.),
                "underprediction_fraction": float((sub_error < 0).mean()),
                "mean_actual_power_kw": float(subset["power_w"].mean() / 1000.),
                "mean_admission_bound_kw": float(subset["bound_w"].mean() / 1000.),
                "mean_actual_minus_bound_kw": float(
                    (subset["power_w"] - subset["bound_w"]).mean() / 1000.
                ),
            })
    return pd.DataFrame(rows)


def build_reports(config, selected, new_metrics):
    baseline = pd.read_csv(DEST / "results" / "full_metrics.csv")
    baseline = baseline[(baseline.role == "test") & (baseline.method.str.startswith("OCR-"))].copy()
    baseline["method"] = baseline.method.map({
        "OCR-BF": "OCR-BF",
        "OCR-NOANCHOR": "OCR-NOANCHOR",
        "OCR-NOINNOV": "OCR-NOINNOV",
    }).fillna(baseline.method)
    old_order = pd.read_csv(DEST / "results" / "reward_order_ablation" / "variant_metrics.csv")
    old_order = old_order[old_order.role == "test"].copy()
    old_order["method"] = old_order.method.replace({
        "OCR-BF-EASY": "OCR-EASY",
        "OCR-BF-FCFS": "OCR-FCFS",
    })
    metrics = pd.concat([baseline, old_order, new_metrics], ignore_index=True)
    metrics["risk_feasible"] = metrics.risk_grid20s <= metrics.alpha + 1e-12
    metrics.to_csv(RESULTS / "all_ablation_metrics.csv", index=False)

    win_rows = []
    primary = metrics[metrics.method == "OCR-BF"]
    for method in (
        "OCR-NOANCHOR", "OCR-NOINNOV", "OCR-EASY", "OCR-FCFS",
        "OCR-UnitReward", "OCR-Greedy", "OCR-BB", "OCR-StaticMargin",
    ):
        candidate = metrics[metrics.method == method]
        paired = primary.merge(
            candidate,
            on=["budget_kw", "alpha"],
            suffixes=("_ocr", "_variant"),
            validate="one_to_one",
        )
        feasible = paired[
            paired["risk_feasible_ocr"] & paired["risk_feasible_variant"]
        ]
        win_rows.append({
            "variant": method,
            "jointly_risk_feasible_configurations": int(len(feasible)),
            "ocr_wait_wins_when_jointly_feasible": int(
                (
                    feasible["mean_wait_s_variant"] - feasible["mean_wait_s_ocr"]
                    > np.maximum(np.abs(feasible["mean_wait_s_variant"]), 1.) * 1.e-12
                ).sum()
            ),
            "ocr_slowdown_wins_when_jointly_feasible": int(
                (
                    feasible["mean_slowdown_variant"] - feasible["mean_slowdown_ocr"]
                    > np.maximum(np.abs(feasible["mean_slowdown_variant"]), 1.) * 1.e-12
                ).sum()
            ),
            "mean_wait_reduction_percent": float(
                (100 * (1 - feasible["mean_wait_s_ocr"] / feasible["mean_wait_s_variant"])).mean()
            ) if len(feasible) else np.nan,
            "mean_slowdown_reduction_percent": float(
                (100 * (1 - feasible["mean_slowdown_ocr"] / feasible["mean_slowdown_variant"])).mean()
            ) if len(feasible) else np.nan,
            "variant_risk_feasible_configurations": int(candidate.risk_feasible.sum()),
        })
    wins = pd.DataFrame(win_rows)
    wins.to_csv(RESULTS / "win_summary.csv", index=False)

    per_solver = []
    for row in new_metrics[new_metrics.method.isin(["OCR-Greedy", "OCR-BB"])].itertuples(index=False):
        tag = f"{row.method}_B{int(row.budget_kw)}_a{row.alpha:.2f}.npz"
        archive_path = RESULTS / "telemetry" / tag
        if not archive_path.exists():
            continue
        with np.load(archive_path, allow_pickle=False) as archive:
            summary = archive["solver_summary"]
        if len(summary) == 10:
            (
                solves, improved, final_reward, greedy_reward, upper, expanded,
                exact, max_gap, max_exp, improved_over_greedy,
            ) = summary
        else:
            (
                solves, improved, final_reward, greedy_reward, upper, expanded,
                exact, max_gap, max_exp,
            ) = summary
            improved_over_greedy = 0
        per_solver.append({
            "method": row.method,
            "budget_kw": row.budget_kw,
            "alpha": row.alpha,
            "solver_calls": int(solves),
            "total_bnb_reward": float(final_reward),
            "total_best_greedy_reward_on_same_bnb_calls": float(greedy_reward),
            "reward_gain_over_best_greedy_percent": float(
                100 * (final_reward / greedy_reward - 1)
            ) if greedy_reward else 0.,
            "calls_improved_over_legacy_initializer": int(improved),
            "calls_improved_over_best_greedy": int(improved_over_greedy),
            "fraction_calls_improved_over_best_greedy": float(
                improved_over_greedy / solves
            ) if solves else 0.,
            "mean_expansions_per_call": float(expanded / solves) if solves else 0.,
            "exact_certificate_fraction": float(exact / solves) if solves else 0.,
            "largest_relative_dual_gap": float(max_gap),
            "max_expansion_limit_observed": float(max_exp),
        })
    solver_df = pd.DataFrame(per_solver)
    solver_df.to_csv(RESULTS / "solver_comparison.csv", index=False)

    diagnostic = noanchor_diagnostics()
    diagnostic.to_csv(RESULTS / "noanchor_diagnostics.csv", index=False)

    table_rows = []
    methods = (
        "OCR-BF", "OCR-NOANCHOR", "OCR-NOINNOV", "OCR-EASY", "OCR-FCFS",
        "OCR-UnitReward", "OCR-Greedy", "OCR-BB", "OCR-StaticMargin",
    )
    lookup = {
        (r.method, int(r.budget_kw), float(r.alpha)): r
        for r in metrics.itertuples(index=False)
    }
    for budget in BUDGETS:
        for target in TARGETS:
            row = {"Budget_kW": budget, "risk_target_percent": int(100 * target)}
            for method in methods:
                r = lookup[(method, budget, target)]
                row[f"{method}_wait_h"] = r.mean_wait_s / 3600.
                row[f"{method}_mean_bounded_slowdown"] = r.mean_slowdown
                row[f"{method}_R_K_percent"] = 100 * r.risk_grid20s
                row[f"{method}_risk_feasible"] = bool(r.risk_grid20s <= target + 1e-12)
            table_rows.append(row)
    table = pd.DataFrame(table_rows)
    table.to_csv(RESULTS / "table7_all_metrics.csv", index=False)

    workbook_path = RESULTS / "D11_ablation_results.xlsx"
    with pd.ExcelWriter(workbook_path, engine="openpyxl") as writer:
        table.to_excel(writer, sheet_name="Table 7 full metrics", index=False)
        wins.to_excel(writer, sheet_name="Feasible win summary", index=False)
        selected.to_excel(writer, sheet_name="Static-margin selection", index=False)
        solver_df.to_excel(writer, sheet_name="B&B vs best greedy", index=False)
        diagnostic.to_excel(writer, sheet_name="NOANCHOR diagnostics", index=False)
        metrics.to_excel(writer, sheet_name="Raw metrics", index=False)
        for sheet in writer.book.worksheets:
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            sheet.sheet_view.showGridLines = False
            for cell in sheet[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="264653")
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            for column in sheet.columns:
                letter = get_column_letter(column[0].column)
                width = min(38, max(11, max(len(str(c.value or "")) for c in column) + 2))
                sheet.column_dimensions[letter].width = width
            for row in sheet.iter_rows(min_row=2):
                for cell in row:
                    cell.alignment = Alignment(vertical="center", wrap_text=True)

    audit = {
        "experiment": "D11 reward, search, and feedback ablations",
        "replayed_new_test_runs": int(len(new_metrics)),
        "budgets_kw": list(BUDGETS),
        "risk_targets": list(TARGETS),
        "candidate_window": 64,
        "search_budget": SEARCH_BUDGET,
        "telemetry_seconds": 20,
        "fixed_margin_grid_w_per_effective_node": [
            min(FIXED_PRICE_GRID), max(FIXED_PRICE_GRID), 50
        ],
        "fixed_margin_selection": "calibration-only; feasible settings ranked by wait then slowdown",
        "risk_metric": "R_K from independently checked complete 20-second grid",
        "same_arrivals_predictions_capacity_and_power_traces": True,
        "workbook": workbook_path.name,
        "wins": wins.to_dict(orient="records"),
    }
    (RESULTS / "experiment_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print("\nRISK-FEASIBLE WIN SUMMARY")
    print(wins.to_string(index=False))
    print(f"\nWORKBOOK {workbook_path}")
    print(f"NOANCHOR DIAGNOSTICS\n{diagnostic.to_string(index=False)}")
    return workbook_path, wins


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--rerun-bb", action="store_true")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    gain_by_budget = config["selected_gain"]["1"]

    if args.smoke:
        jobs, arrays = load_jobs(limit=2000)
        output = simulate_one(
            "OCR-Greedy-smoke", 500, 0.02, jobs, arrays,
            gain_by_budget["500"], greedy_only=True,
        )
        print("SMOKE", len(output["starts"]), output["solver_summary"].tolist())
        return

    all_jobs, all_arrays = load_jobs()
    cal_jobs, cal_arrays = load_jobs(calibration_only=True)
    selected = calibrate_fixed_prices(config, cal_jobs, cal_arrays)
    rows = []
    selected_lookup = {
        (int(r.budget_kw), float(r.alpha)): int(r.fixed_price)
        for r in selected.itertuples(index=False)
    }
    total = len(BUDGETS) * len(TARGETS) * 4
    completed = 0
    for budget in BUDGETS:
        gain = gain_by_budget[str(budget)]
        for target in TARGETS:
            variants = (
                ("OCR-UnitReward", 5, False, False, 50.),
                ("OCR-Greedy", 6, False, True, 50.),
                ("OCR-BB", 6, False, False, 50.),
                ("OCR-StaticMargin", 6, True, False,
                 float(selected_lookup[(budget, target)])),
            )
            for name, objective, frozen, greedy_only, price in variants:
                completed += 1
                print(f"[test replay {completed}/{total}] {name}, B={budget}, alpha={target}", flush=True)
                tag = f"{name}_B{budget}_a{target:.2f}"
                cached = RESULTS / "runs" / f"{tag}.csv"
                cached_audit = RESULTS / "audits" / f"{tag}.json"
                if cached.exists() and cached_audit.exists() and not (
                    args.rerun_bb and name == "OCR-BB"
                ):
                    rows.append(pd.read_csv(cached).iloc[0].to_dict())
                    print(f"SKIP {tag}", flush=True)
                    continue
                output = simulate_one(
                    name, budget, target, all_jobs, all_arrays, gain,
                    objective=objective, frozen=frozen, fixed_price=price,
                    greedy_only=greedy_only,
                )
                rows.append(save_test_result(
                    name, budget, target, output, all_jobs, all_arrays,
                    gain, fixed_price=price if frozen else None,
                    force=args.rerun_bb and name == "OCR-BB",
                ))
    new_metrics = pd.DataFrame(rows)
    new_metrics.to_csv(RESULTS / "new_variant_metrics.csv", index=False)
    build_reports(config, selected, new_metrics)


if __name__ == "__main__":
    main()
