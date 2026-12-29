"""Populate the three D10 LaTeX tables from the author's updated workbook."""
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import re

from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parents[3]
WORKBOOK = ROOT / "artifacts/exceedance_severity/OCR-BF_D10_Paper_Tables.xlsx"
PAPER = ROOT / "paper-output"
BEGIN = "    % BEGIN D10 EXCEEDANCE TABLE"
END = "    % END D10 EXCEEDANCE TABLE"
POLICIES = ["OCR-BF", "DPB-BF", "MIR-BF", "GLOBAL-RC20", "SCAR-RC20"]
CONFIGS = [(b, a) for b in (350, 500, 650) for a in (1, 2, 5)]


def read_table(sheet):
    cells = list(sheet.iter_rows(min_row=4, max_row=48, max_col=18, values_only=True))
    groups = defaultdict(dict)
    budget = alpha = None
    for b, a, label, *values in cells:
        budget = b if b is not None else budget
        alpha = a if a is not None else alpha
        policy = label.removesuffix(" †")
        assert policy not in groups[budget, alpha] and len(values) == 15
        assert (values[0] > alpha) == (label != policy)
        groups[budget, alpha][policy] = values
    assert list(groups) == CONFIGS
    assert all(list(group) == POLICIES for group in groups.values())
    return groups


def format_value(value, index):
    if index >= 11:
        return f"{int(value):,}".replace(",", r"{,}")
    quantum = Decimal("0.0001" if index == 0 else "0.01")
    return str(Decimal(str(value)).quantize(quantum, rounding=ROUND_HALF_UP))


def table(groups, configs, compact=False):
    lines = [
        r"\begingroup",
        r"\fontsize{8}{9.5}\selectfont" if compact else r"\fontsize{8}{10}\selectfont",
        r"\setlength{\tabcolsep}{1.6pt}",
        r"\renewcommand{\arraystretch}{1.01}" if compact else r"\renewcommand{\arraystretch}{1.06}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}ccl*{15}{r}@{}}",
        r"    \toprule",
        r"    Budget & $\alpha$ & \multirow{2}{*}{Policy} & $R_K$ & "
        r"\multicolumn{2}{c}{Mean} & \multicolumn{2}{c}{Median} & \multicolumn{2}{c}{P95} & "
        r"\multicolumn{2}{c}{Maximum} & \multicolumn{2}{c}{Duration (h)} & "
        r"\multicolumn{3}{c}{Episodes} & Forced \\",
        r"    \cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}\cmidrule(lr){11-12}"
        r"\cmidrule(lr){13-14}\cmidrule(lr){15-17}",
        r"    (kW) & (\%) & & (\%) & kW & \% & kW & \% & kW & \% & kW & \% & "
        r"Grid & Trace & Count & P95 & Max. & starts \\",
        r"    \midrule",
    ]
    for i, (budget, alpha) in enumerate(configs):
        if i:
            lines.append(r"    \midrule" if alpha == 1 else r"    \cmidrule(l){2-18}")
        group = groups[budget, alpha]
        best = [min(x[j] for x in group.values() if x[0] <= alpha) for j in range(15)]
        for k, (policy, values) in enumerate(group.items()):
            feasible = values[0] <= alpha
            name = r"\textbf{OCR-BF}" if policy == "OCR-BF" else policy
            cells = [
                rf"\multirow{{15}}{{*}}{{{budget}}}" if not k and alpha == 1 else "",
                rf"\multirow{{5}}{{*}}{{{alpha}}}" if not k else "",
                name,
            ]
            for j, value in enumerate(values):
                text = format_value(value, j)
                if feasible and j not in (11, 14) and abs(value - best[j]) <= 1e-10:
                    text = rf"\textbf{{{text}}}"
                elif j == 0 and not feasible:
                    text += r"$^{\dagger}$"
                cells.append(text)
            lines.append("    " + " & ".join(cells) + r" \\")
    lines += [
        r"    \bottomrule",
        r"\end{tabular*}\par",
        r"\vspace{2pt}",
        r"\begin{minipage}{\linewidth}",
        r"    \raggedright\fontsize{8}{10}\selectfont",
        r"    $^{\dagger}$ denotes $R_K>\alpha$. Bold values mark minima among",
        r"    risk-feasible policies, including ties. Episode and forced-start counts",
        r"    are descriptive. Mean, median, P95, and maximum are computed over exceeding",
        r"    readings, in kW and as a percentage of budget. P95 is the 95th percentile.",
        r"    Grid duration equals the number of exceeding readings times 20~s; trace",
        r"    duration is the time above budget on the reconstructed power trajectory.",
        r"    Episode P95 and Max.\ are measured in consecutive 20-s monitoring points.",
        r"\end{minipage}",
        r"\endgroup",
    ]
    return "\n".join("    " + line for line in lines)


def populate(path, fragments):
    source = path.read_bytes().decode("utf-8")
    newline = "\r\n" if "\r\n" in source else "\n"
    blocks = list(re.finditer(re.escape(BEGIN) + r"\r?\n.*?" + re.escape(END), source, re.S))
    assert len(blocks) == len(fragments)
    for block, fragment in reversed(list(zip(blocks, fragments))):
        body = newline.join([BEGIN, fragment.replace("\n", newline), END])
        source = source[:block.start()] + body + source[block.end():]
    path.write_bytes(source.encode("utf-8"))


def main():
    workbook = load_workbook(WORKBOOK, data_only=True, read_only=True)
    try:
        primary = read_table(workbook["Primary"])
        fixed = read_table(workbook["Fixed interval"])
    finally:
        workbook.close()
    PAPER.mkdir(parents=True, exist_ok=True)
    output = PAPER / "supplementary_tables_S1_S2.tex"
    output.write_text(
        table(primary, CONFIGS, compact=True) + "\n\n"
        + table(fixed, CONFIGS, compact=True),
        encoding="utf-8",
    )
    print(f"Exported duration-normalized and fixed-interval table snippets to {output}.")


if __name__ == "__main__":
    main()
