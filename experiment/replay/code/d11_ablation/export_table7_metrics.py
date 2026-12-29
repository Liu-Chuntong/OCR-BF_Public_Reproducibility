"""Export the three Table 7 metrics without treating the OCR-BB rerun as a variant."""

from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

RESULTS = Path(__file__).resolve().parents[2] / "results" / "d11_ablation"
METHODS = (
    "OCR-BF", "OCR-NOANCHOR", "OCR-NOINNOV", "OCR-EASY", "OCR-FCFS",
    "OCR-UnitReward", "OCR-Greedy", "OCR-StaticMargin",
)
KEYS = ["budget_kw", "alpha"]
CONFIGS = pd.MultiIndex.from_product(
    [(350, 500, 650), (0.01, 0.02, 0.05)], names=KEYS
)


def main():
    source = RESULTS / "all_ablation_metrics.csv"
    columns = ["method", *KEYS, "role", "mean_wait_s", "mean_slowdown", "risk_grid20s"]
    raw = pd.read_csv(source, usecols=columns, float_precision="round_trip")
    data = raw.loc[raw.method.isin(METHODS) & raw.role.eq("test")].copy()
    data["mean_wait_h"] = data.mean_wait_s / 3600
    data["risk_feasible"] = data.risk_grid20s <= data.alpha
    if len(data) != len(METHODS) * len(CONFIGS) or data.isna().any().any():
        raise ValueError("Missing, duplicate, or incomplete Table 7 results")
    indexed = data.set_index(["method", *KEYS], verify_integrity=True)
    runs = {method: indexed.loc[method].reindex(CONFIGS) for method in METHODS}
    if any(frame.isna().any().any() for frame in runs.values()):
        raise ValueError("Unexpected Table 7 configuration")

    base = runs["OCR-BF"]
    feasible = pd.DataFrame({method: frame.risk_feasible for method, frame in runs.items()})
    summary = []
    for method in METHODS[1:]:
        variant = runs[method]
        joint = feasible["OCR-BF"] & feasible[method]
        record = [method, int(feasible[method].sum()), int(joint.sum())]
        for metric in ("mean_wait_h", "mean_slowdown"):
            comparison = variant.loc[joint, metric]
            ocr = base.loc[joint, metric]
            tied = np.isclose(ocr, comparison, rtol=1e-12, atol=1e-12)
            record.extend([int(((ocr < comparison) & ~tied).sum()), (1 - ocr / comparison).mean()])
        summary.append(record)
    wins = pd.DataFrame(summary, columns=[
        "Variant", "Variant feasible (of 9)", "Jointly feasible",
        "OCR-BF wait wins", "Mean wait reduction", "OCR-BF slowdown wins",
        "Mean slowdown reduction",
    ])
    details = indexed.loc[list(METHODS)].reset_index()[
        ["budget_kw", "alpha", "method", "mean_wait_h", "mean_slowdown",
         "risk_grid20s", "risk_feasible"]
    ].rename(columns={
        "budget_kw": "Budget (kW)", "alpha": "Risk target", "method": "Policy",
        "mean_wait_h": "Mean wait (h)", "mean_slowdown": "Mean bounded slowdown",
        "risk_grid20s": "R_K", "risk_feasible": "Risk feasible",
    }).sort_values(["Budget (kW)", "Risk target"], kind="stable")

    path = RESULTS / "Table7_Ablation_Three_Metrics.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for title, metric, fmt in (
            ("Mean wait (h)", "mean_wait_h", "0.000"),
            ("Mean bounded slowdown", "mean_slowdown", "0.000"),
            ("R_K (%)", "risk_grid20s", "0.000000%"),
        ):
            table = pd.DataFrame({method: frame[metric] for method, frame in runs.items()})
            table.index.names = ["Budget (kW)", "Risk target"]
            table.reset_index().to_excel(writer, sheet_name=title, index=False)
            sheet = writer.sheets[title]
            for i, (_, row) in enumerate(table.iterrows(), start=2):
                sheet.cell(i, 2).number_format = "0%"
                valid = feasible.iloc[i - 2]
                best = row[valid].min()
                for j, method in enumerate(METHODS, start=3):
                    cell = sheet.cell(i, j)
                    cell.number_format = fmt if valid[method] else fmt + ' "\u2020"'
                    if valid[method] and np.isclose(row[method], best, rtol=1e-12, atol=1e-12):
                        cell.font = Font(bold=True)
        wins.to_excel(writer, sheet_name="Risk-feasible summary", index=False)
        details.to_excel(writer, sheet_name="All 72 results", index=False)
        for sheet_name, formats in (
            ("Risk-feasible summary", {5: "0.00%", 7: "0.00%"}),
            ("All 72 results", {2: "0%", 4: "0.000", 5: "0.000", 6: "0.000000%"}),
        ):
            for cells in writer.sheets[sheet_name].iter_rows(min_row=2):
                for j, fmt in formats.items():
                    cells[j - 1].number_format = fmt
        pd.DataFrame([
            ("Coverage", "Nine test configurations, OCR-BF and seven ablation variants."),
            ("Source", source.name),
            ("Risk feasibility", "R_K is the active 20-second grid exceedance proportion. Equality to the target is feasible."),
            ("\u2020", "R_K exceeds the risk target; feasibility uses unrounded values."),
            ("Bold", "Lowest value among risk-feasible methods in each configuration."),
            ("Win counts", "Only configurations in which OCR-BF and the variant both meet the risk target."),
            ("Mean reduction", "Arithmetic mean of paired relative reductions over jointly feasible configurations."),
        ], columns=["Item", "Definition"]).to_excel(writer, sheet_name="Notes", index=False)
        for sheet in writer.book.worksheets:
            sheet.freeze_panes = "C2" if sheet.title in (
                "Mean wait (h)", "Mean bounded slowdown", "R_K (%)"
            ) else "A2"
            sheet.auto_filter.ref = sheet.dimensions
            sheet.sheet_view.showGridLines = False
            for cell in sheet[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="264653")
                cell.alignment = Alignment(horizontal="center")
                width = max(14, len(str(cell.value)) + 3)
                if sheet.title == "Notes" and cell.column == 2:
                    width = 107
                sheet.column_dimensions[get_column_letter(cell.column)].width = width
    print(wins.to_string(index=False))
    print(path.name)


if __name__ == "__main__":
    main()
