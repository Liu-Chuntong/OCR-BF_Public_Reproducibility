"""Run EASY-order and strict-FCFS ablations with the OCR-BF power model."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[1]
ROOT = DEST.parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(DEST / "code"))
sys.path.insert(0, str(HERE))

from batch_simulator_order import simulate_batch
from independent_power import reconstruct_grid
from run_batch import load
from run_experiments import EPOCH, TEST, independent_audit, metric_rows

RESULTS = DEST / "results" / "reward_order_ablation"
METHODS = {
    "OCR-BF-EASY": 1,
    "OCR-BF-FCFS": 2,
}
BUDGETS = (350, 500, 650)
TARGETS = (0.01, 0.02, 0.05)
CAPACITY = 980
INITIAL_PRICE = 50.0
SEARCH_BUDGET = 256
MONITOR_SECONDS = 20.0


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_one(name, order_mode, budget, target, jobs, arrays, gain):
    tag = f"{name}_B{budget}_a{target:.2f}"
    audit_path = RESULTS / "audits" / f"{tag}.json"
    metrics_path = RESULTS / "runs" / f"{tag}.csv"
    schedule_path = RESULTS / "schedules" / f"{tag}.parquet"
    if audit_path.exists() and metrics_path.exists() and schedule_path.exists():
        print(f"SKIP {tag}", flush=True)
        return pd.read_csv(metrics_path).iloc[-1].to_dict()

    started = time.time()
    result = simulate_batch(
        *arrays,
        1,
        CAPACITY,
        budget * 1000.0,
        target,
        gain,
        (TEST - EPOCH).total_seconds(),
        float(jobs.arrival_s.max()),
        0,
        rank_runtime=jobs.pred_runtime_s.to_numpy(float),
        batch=False,
        objective=6,
        adaptive=False,
        initial_price=INITIAL_PRICE,
        search_budget=SEARCH_BUDGET,
        exposure_mode=1,
        selection_mode=order_mode,
    )
    elapsed = time.time() - started
    starts, trace, statistics, launches, diagnostic, account = result[:6]
    audit = independent_audit(starts, jobs)
    counts, peak_power, _ = reconstruct_grid(
        starts,
        arrays[1],
        arrays[3],
        arrays[7],
        arrays[8],
        arrays[9],
        budget * 1000.0,
        (TEST - EPOCH).total_seconds(),
        float(jobs.arrival_s.max()),
        0,
    )
    if not np.array_equal(counts, statistics[:, 8:10]):
        raise AssertionError(f"Independent risk-grid mismatch for {tag}")

    rows = metric_rows(
        name, budget * 1000.0, target, starts, jobs, statistics,
        launches, diagnostic, elapsed, "phase"
    )
    test_row = next(row for row in rows if row["role"] == "test")
    test_row["risk_feasible"] = bool(test_row["risk_grid20s"] <= target + 1e-12)
    test_row["independent_peak_power_kw"] = peak_power / 1000.0
    test_row["independent_grid_checked"] = True
    test_row["independent_nodes_checked"] = True
    test_row["ordering_definition"] = (
        "EASY reservation and arrival-order backfill; skip infeasible candidates"
        if order_mode == 1 else
        "strict arrival order; stop at the first infeasible candidate"
    )
    test_row["controller_gain"] = gain
    test_row["initial_price_w_per_node"] = INITIAL_PRICE
    test_row["search_budget"] = SEARCH_BUDGET
    test_row["candidate_window"] = 64
    pd.DataFrame(rows).to_csv(metrics_path, index=False)

    schedule = jobs[
        ["source_row", "job_id", "role", "submit_time", "num_nodes_req",
         "run_time", "pred_mean_w", "power_mean_w"]
    ].copy()
    schedule["start_s"] = starts
    schedule["finish_s"] = starts + arrays[1]
    schedule["wait_s"] = starts - arrays[0]
    schedule.to_parquet(schedule_path, index=False)
    audit.update({
        "method": name,
        "budget_kw": budget,
        "target": target,
        "elapsed_seconds": elapsed,
        "independent_grid_checked": True,
        "independent_peak_power_kw": peak_power / 1000.0,
        "risk_counts_equal_independent_grid": True,
        "ordering_definition": test_row["ordering_definition"],
    })
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(
        f"DONE {tag} wait_h={test_row['mean_wait_s'] / 3600:.4f} "
        f"slowdown={test_row['mean_slowdown']:.4f} "
        f"risk={100 * test_row['risk_grid20s']:.4f}% "
        f"seconds={elapsed:.2f}",
        flush=True,
    )
    return test_row


def build_workbook(ocr_metrics, variant_metrics):
    combined = pd.concat([ocr_metrics, variant_metrics], ignore_index=True)
    combined["risk_feasible"] = combined["risk_grid20s"] <= combined["alpha"] + 1e-12
    lookup = {
        (row.method, int(row.budget_kw), float(row.alpha)): row
        for row in combined.itertuples(index=False)
    }
    table_rows = []
    comparison_rows = []
    methods = ("OCR-BF", "OCR-BF-EASY", "OCR-BF-FCFS")
    for budget in BUDGETS:
        for target in TARGETS:
            records = {
                method: lookup[(method, budget, target)]
                for method in methods
            }
            row = {"Budget (kW)": budget, "Risk target (%)": int(target * 100)}
            for method in methods:
                result = records[method]
                wait_h = result.mean_wait_s / 3600.0
                row[method] = (
                    f"{wait_h:.3f}" if result.risk_grid20s <= target + 1e-12
                    else f"{wait_h:.3f}†"
                )
            table_rows.append(row)
            baseline = records["OCR-BF"]
            for method in methods[1:]:
                candidate = records[method]
                comparison_rows.append({
                    "Budget (kW)": budget,
                    "Risk target (%)": int(target * 100),
                    "Variant": method,
                    "OCR-BF risk (%)": 100 * baseline.risk_grid20s,
                    "Variant risk (%)": 100 * candidate.risk_grid20s,
                    "OCR-BF feasible": baseline.risk_grid20s <= target + 1e-12,
                    "Variant feasible": candidate.risk_grid20s <= target + 1e-12,
                    "OCR-BF mean wait (h)": baseline.mean_wait_s / 3600.0,
                    "Variant mean wait (h)": candidate.mean_wait_s / 3600.0,
                    "Wait reduction vs. variant (%)":
                        100 * (1 - baseline.mean_wait_s / candidate.mean_wait_s),
                    "OCR-BF mean bounded slowdown": baseline.mean_slowdown,
                    "Variant mean bounded slowdown": candidate.mean_slowdown,
                    "Slowdown reduction vs. variant (%)":
                        100 * (1 - baseline.mean_slowdown / candidate.mean_slowdown),
                    "Jointly risk-feasible":
                        (baseline.risk_grid20s <= target + 1e-12)
                        and (candidate.risk_grid20s <= target + 1e-12),
                })
    table = pd.DataFrame(table_rows)
    comparisons = pd.DataFrame(comparison_rows)
    summaries = []
    for method in methods[1:]:
        subset = comparisons[
            (comparisons["Variant"] == method)
            & comparisons["Jointly risk-feasible"]
        ]
        summaries.append({
            "Variant": method,
            "Jointly risk-feasible configurations": len(subset),
            "OCR-BF lower mean wait wins": int(
                (subset["OCR-BF mean wait (h)"] < subset["Variant mean wait (h)"]).sum()
            ),
            "OCR-BF lower slowdown wins": int(
                (subset["OCR-BF mean bounded slowdown"]
                 < subset["Variant mean bounded slowdown"]).sum()
            ),
            "Mean wait reduction, jointly feasible (%)":
                subset["Wait reduction vs. variant (%)"].mean(),
            "Mean slowdown reduction, jointly feasible (%)":
                subset["Slowdown reduction vs. variant (%)"].mean(),
        })

    workbook = RESULTS / "OCRBF_EASY_FCFS_Table7.xlsx"
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        table.to_excel(writer, sheet_name="Table 7", index=False, startrow=0)
        pd.DataFrame([
            ["†", "Observed risk exceeds the target; such cells are not counted as risk-feasible wins."],
            ["EASY", "Queue-head reservation; scan candidates in arrival order and skip infeasible candidates."],
            ["FCFS", "Strict arrival order; stop at the first infeasible candidate."],
            ["Control", "Both variants retain the OCR-BF power model, feedback, parameters, and resource constraints."],
        ], columns=["Note", "Definition"]).to_excel(
            writer, sheet_name="Table 7", index=False, startrow=len(table) + 3
        )
        comparisons.to_excel(writer, sheet_name="All metrics", index=False)
        pd.DataFrame(summaries).to_excel(writer, sheet_name="Win summary", index=False)
        combined.to_excel(writer, sheet_name="Raw runs", index=False)
        for sheet in writer.book.worksheets:
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            for cell in sheet[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="264653")
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            for column in sheet.columns:
                letter = get_column_letter(column[0].column)
                width = min(42, max(12, max(len(str(cell.value or "")) for cell in column) + 2))
                sheet.column_dimensions[letter].width = width
            sheet.sheet_view.showGridLines = False
            for row in sheet.iter_rows(min_row=2):
                for cell in row:
                    cell.alignment = Alignment(vertical="center", wrap_text=True)
            if sheet.title == "Table 7":
                for row in range(2, len(table) + 2):
                    for column in range(1, 5):
                        sheet.cell(row, column).border = Border(
                            bottom=Side(style="hair", color="AAB7B8")
                        )
                for row in range(len(table) + 4, len(table) + 8):
                    sheet.cell(row, 1).font = Font(bold=True)
    return workbook, comparisons, pd.DataFrame(summaries)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    for folder in ("audits", "runs", "schedules"):
        (RESULTS / folder).mkdir(parents=True, exist_ok=True)
    jobs, arrays = load()
    config_path = ROOT / "calibration" / "results_final" / "frozen_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    rows = []
    for budget in BUDGETS:
        gain = config["selected_gain"]["1"][str(budget)]
        for target in TARGETS:
            rows.append(run_one(
                "OCR-BF-EASY", 1, budget, target, jobs, arrays, gain
            ))
            rows.append(run_one(
                "OCR-BF-FCFS", 2, budget, target, jobs, arrays, gain
            ))
    variants = pd.DataFrame(rows)
    ocr = pd.read_csv(DEST / "results" / "full_metrics.csv")
    ocr = ocr[(ocr.method == "OCR-BF") & (ocr.role == "test")].copy()
    ocr["method"] = "OCR-BF"
    ocr["risk_feasible"] = ocr.risk_grid20s <= ocr.alpha + 1e-12
    expected = len(BUDGETS) * len(TARGETS)
    if len(ocr) != expected or len(variants) != expected * len(METHODS):
        raise AssertionError("Unexpected number of full replay metric rows")
    workbook, comparisons, summaries = build_workbook(ocr, variants)
    variants.to_csv(RESULTS / "variant_metrics.csv", index=False)
    comparisons.to_csv(RESULTS / "paired_comparisons.csv", index=False)
    audit = {
        "experiment": "OCR-BF power model with EASY-order and strict-FCFS selection",
        "full_replays": len(variants),
        "jobs_per_replay": int(len(jobs)),
        "test_jobs": int((jobs.role == "test").sum()),
        "budget_kw": list(BUDGETS),
        "risk_targets": list(TARGETS),
        "parameters": {
            "candidate_window": 64,
            "monitor_seconds": MONITOR_SECONDS,
            "search_budget": SEARCH_BUDGET,
            "initial_price_w_per_node": INITIAL_PRICE,
            "gain_by_budget": {str(b): config["selected_gain"]["1"][str(b)] for b in BUDGETS},
            "same_as_primary_ocr_bf": True,
        },
        "ordering": {
            "OCR-BF-EASY": "Queue-head reservation, arrival-order backfill, skip infeasible candidates.",
            "OCR-BF-FCFS": "Strict arrival order; stop at the first infeasible candidate.",
        },
        "independent_grid_and_capacity_checks": True,
        "table7_workbook": workbook.name,
        "summary": summaries.to_dict(orient="records"),
    }
    audit_path = RESULTS / "experiment_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"WORKBOOK {workbook}", flush=True)
    print(summaries.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
