"""Create the English publication tables from the D10 audit, without rerunning the simulator."""
from pathlib import Path
from math import isclose
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.page import PageMargins


OUT = Path(__file__).resolve().parents[3] / "artifacts" / "exceedance_severity"
FILE = OUT / "OCR-BF_D10_Paper_Tables.xlsx"
ORDER = ["OCR-BF", "DPB-BF", "MIR-BF", "GLOBAL-RC20", "SCAR-RC20"]
MODES = {"phase": "Primary", "interval20": "Fixed interval"}
METRICS = ["risk", "mean_kw", "mean_pct", "p50_kw", "p50_pct", "p95_kw", "p95_pct",
           "max_kw", "max_pct", "hours", "trace_hours", "episodes", "p95_ticks", "max_ticks", "forced"]
RULE = Side(style="medium", color="000000")
THIN = Side(style="thin", color="000000")
DIVIDER = Side(style="thin", color="AAAAAA")


def put(ws, row, col, value, *, span=1, height=1, bold=False, size=9, align="center",
        fmt="General", top=None, bottom=None, wrap=False):
    if span > 1 or height > 1:
        ws.merge_cells(start_row=row, end_row=row+height-1, start_column=col, end_column=col+span-1)
    c = ws.cell(row, col, value)
    c.font = Font(name="Times New Roman", size=size, bold=bold, color="000000")
    c.alignment = Alignment(horizontal=align, vertical="center", wrap_text=wrap)
    c.number_format = fmt
    for j in range(col, col+span):
        ws.cell(row, j).border = Border(top=top, bottom=bottom if height == 1 else None)
        if height > 1:
            ws.cell(row+height-1, j).border = Border(bottom=bottom)


def setup(book, name, widths, title, last):
    ws = book.create_sheet(name)
    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = 105
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.paperSize = ws.PAPERSIZE_A4
    ws.page_setup.orientation = "portrait"
    ws.page_setup.fitToWidth = ws.page_setup.fitToHeight = 1
    ws.page_margins = PageMargins(left=.47, right=.47, top=.5, bottom=.5, header=.2, footer=.2)
    ws.print_options.horizontalCentered = True
    ws.print_area = f"A1:{get_column_letter(len(widths))}{last}"
    for col, width in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(col)].width = width
    for row in range(1, last+1):
        ws.row_dimensions[row].height = 13
    ws.row_dimensions[1].height = 23
    put(ws, 1, 1, title, span=len(widths), size=11, bold=True, align="left")
    return ws


def note(ws, row, text):
    ws.row_dimensions[row].height = 14
    put(ws, row, 1, text, span=ws.max_column, size=8.5, align="left")


def table(book, data, mode):
    title = ("Power exceedances under duration-normalized reconstruction."
             if mode == "phase" else "Power exceedances under fixed 20-s reconstruction.")
    ws = setup(book, MODES[mode], [6.6, 4.4, 14.4, 8.3, 6.5, 5.6, 6.5, 5.6, 7.2, 6.4,
                                 7.2, 6.4, 7.2, 7.2, 6.5, 5.3, 5.3, 6.6], title, 52)
    ws.freeze_panes = "D4"
    for j, (line1, line2) in enumerate([("Budget","(kW)"), ("α","(%)"), ("Policy",""),
                                          ("Risk","(%)"), ("Forced","starts")]):
        col = j+1 if j < 4 else 18
        if not line2:
            put(ws, 2, col, line1, height=2, bold=True, top=RULE, bottom=THIN)
        else:
            put(ws, 2, col, line1, bold=True, top=RULE)
            put(ws, 3, col, line2, bottom=THIN)
    for col, name, labels in [(5,"Mean",("kW","%")), (7,"Median",("kW","%")),
                              (9,"P95",("kW","%")), (11,"Maximum",("kW","%")),
                              (13,"Duration (h)",("Grid","Trace")), (15,"Episodes",("Count","P95","Max."))]:
        put(ws, 2, col, name, span=len(labels), bold=True, top=RULE, bottom=DIVIDER)
        for offset, label in enumerate(labels):
            put(ws, 3, col+offset, label, bottom=THIN)
    row = 4
    for budget, block in data.groupby("budget_kw"):
        put(ws, row, 1, budget, height=15, bottom=RULE if budget == 650 else THIN)
        for alpha, group in block.groupby("alpha"):
            group = group.set_index("method").loc[ORDER]
            bottom = (RULE if budget == 650 else THIN) if alpha == .05 else DIVIDER
            put(ws, row, 2, round(100*alpha), height=5, bottom=bottom)
            best = group.loc[group.feasible, METRICS].min()
            for method, rec in group.iterrows():
                edge = bottom if method == ORDER[-1] else None
                put(ws, row, 3, method, align="left", bold=method == ORDER[0], bottom=edge)
                for col, key in enumerate(METRICS, 4):
                    value, fmt = rec[key], "0.00"
                    if key == "risk":
                        value *= 100
                        fmt = "0.0000" if rec.feasible else '0.0000"†"'
                    elif col >= 15:
                        fmt = "#,##0"
                    win = (rec.feasible and key not in ("episodes", "forced")
                           and isclose(rec[key], best[key], abs_tol=1e-10, rel_tol=0))
                    put(ws, row, col, value, bold=win, fmt=fmt, bottom=edge)
                row += 1
    note(ws, 49, "Risk is the percentage of active 20-s readings above budget. † marks risk above α. Bold values are minima among feasible policies, including ties.")
    note(ws, 50, "Mean, median, P95 and maximum describe excess power at violating readings, in kW and as a percentage of the budget. P95 is the 95th percentile.")
    note(ws, 51, "Grid duration equals the number of violating readings times 20 s. Trace duration integrates time above budget over the reconstructed power trace.")
    note(ws, 52, "Episode P95 and maximum count consecutive violating readings. Episode and forced-start counts are descriptive. No forced start contributed to an exceedance.")


def forced_table(book, data):
    ws = setup(book, "Forced starts", [15, 15, 11, 10, 10, 11, 11, 12, 11, 11],
               "Forced solo starts and their contribution to power exceedances.", 27)
    for row, label, headers in [
        (2, "A. Totals over nine configurations per policy and reconstruction",
         ["Reconstruction", "Policy", "All\nstarts", "Forced\nstarts", "Forced\n(%)", "Exceeding\nreadings",
          "Attributed\nreadings", "Attributed\nshare (%)", "Feasible\nbefore", "Feasible\nafter"]),
        (15, "B. Configurations with at least one forced solo start",
         ["Reconstruction", "Policy", "Budget\n(kW)", "α\n(%)", "Forced\nstarts", "Forced\n(%)",
          "Attributed\nreadings", "Attributed\nshare (%)", "Risk\n(%)", "Adjusted\nrisk (%)"])]:
        ws.row_dimensions[row].height = 21
        put(ws, row, 1, label, span=10, align="left", bold=True, size=10)
        ws.row_dimensions[row+1].height = 30
        for col, h in enumerate(headers, 1):
            put(ws, row+1, col, h, bold=True, wrap=True, top=RULE, bottom=THIN)
    row = 4
    for mode, label in MODES.items():
        group = data[data.reconstruction == mode]
        put(ws, row, 1, label, height=5, bottom=THIN if row == 4 else RULE)
        for method in ORDER:
            sub = group[group.method == method]
            totals = sub[["starts_test","forced","exceedances","direct","feasible","adjusted_ok"]].sum()
            vals = [method, totals.starts_test, totals.forced, 100*totals.forced/totals.starts_test,
                    totals.exceedances, totals.direct, 100*totals.direct/totals.exceedances,
                    f"{int(totals.feasible)}/9", f"{int(totals.adjusted_ok)}/9"]
            ws.row_dimensions[row].height = 16
            for col, val in enumerate(vals, 2):
                fmt = "0.0000" if col in [5,8] else ("#,##0" if 3 <= col <= 7 else "General")
                put(ws, row, col, val, fmt=fmt, bold=col == 2 and method == ORDER[0],
                    align="left" if col == 2 else "center", bottom={8: THIN, 13: RULE}.get(row))
            row += 1
    active = data[data.forced > 0].sort_values(["reconstruction", "method", "alpha"],
                                               key=lambda x: x.map({"phase":0,"interval20":1}) if x.name=="reconstruction" else x)
    assert len(active) == 4
    for row, r in enumerate(active.itertuples(), 17):
        ws.row_dimensions[row].height = 16
        vals = [MODES[r.reconstruction], r.method, r.budget_kw, r.alpha*100, r.forced,
                100*r.forced_rate, r.direct, 100*r.direct_share, 100*r.risk, 100*r.adjusted]
        for col, val in enumerate(vals, 1):
            put(ws, row, col, val, align="left" if col == 2 else "center",
                fmt="0.0000" if col in [6,8,9,10] else "General", bottom=RULE if row == 20 else None)
    note(ws, 22, "Primary denotes duration-normalized reconstruction. Fixed interval uses 20-s samples with truncation or last-value holding.")
    note(ws, 23, "A forced solo start admits the head job on an idle platform when its admission bound exceeds the budget.")
    note(ws, 24, "Forced (%) uses all starts during the test period, including queued jobs submitted before the cutoff. Panel A pools counts across replays.")
    note(ws, 25, "Attributed readings are exceedances that disappear after subtracting forced-job power. Their share uses all exceeding readings.")
    note(ws, 26, "Adjusted risk retains the original schedule and active-reading denominator. Feasible counts refer to configurations meeting the risk target.")
    note(ws, 27, "All 39 forced starts occurred at 350 kW. The jobs ran alone and spent zero seconds above budget on the reconstructed traces.")


def main():
    data = pd.read_csv(OUT / "metrics.csv")
    assert len(data) == 90 and data.forced.sum() == 39 and data.direct.sum() == data.solo_seconds.sum() == 0
    assert (data.feasible == (data.risk <= data.alpha)).all()
    book = Workbook()
    book.remove(book.active)
    for mode in MODES:
        table(book, data[data.reconstruction == mode], mode)
    forced_table(book, data)
    book.save(FILE)
    check = load_workbook(FILE)
    for mode, name in MODES.items():
        sheet = check[name]
        sub = data[data.reconstruction == mode]
        for row in range(4, 49):
            policy = sheet.cell(row, 3).value
            group = sub[(sub.budget_kw == sheet.cell(4+(row-4)//15*15, 1).value) &
                        (sub.alpha == sheet.cell(4+(row-4)//5*5, 2).value/100)]
            rec = group[group.method == policy].iloc[0]
            assert ("†" in sheet.cell(row,4).number_format) == (not rec.feasible)
            for col, key in enumerate(METRICS, 4):
                cell = sheet.cell(row, col)
                assert isclose(cell.value, rec[key]*(100 if key == "risk" else 1))
                if key not in ("episodes", "forced"):
                    assert cell.font.bold == (rec.feasible and rec[key] == group.loc[group.feasible, key].min())
    print(FILE)


if __name__ == "__main__":
    main()
