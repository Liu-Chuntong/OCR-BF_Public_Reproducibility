"""Plot projection-prefix diagnostics and the updated exceedance summaries."""
import string

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np
from openpyxl import load_workbook
import pandas as pd

from export_paper_exceedance_tex import CONFIGS, PAPER, POLICIES, ROOT, WORKBOOK, read_table


WIDTH = 177.53 / 25.4
DEST = PAPER / "figures"
COLORS = ["#a42e34", "#416477", "#575757", "#257666", "#7a5b90"]
MARKERS = ["o", "s", "^", "D", "v"]


def style():
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    plt.rcParams.update({
        "font.family": "Times New Roman", "font.size": 9,
        "pdf.fonttype": 42, "svg.fonttype": "none",
        "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": .6,
        "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 8.5,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.labelsize": 8.3, "ytick.labelsize": 8.3,
        "grid.color": "#d6d6d6", "grid.linewidth": .55,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def export(fig, name):
    fig.savefig(DEST / f"{name}.pdf")
    fig.savefig(DEST / f"{name}.png", dpi=300)
    plt.close(fig)


def plot_projection():
    sheet = pd.read_excel(ROOT / "artifacts/projection_audit/OCR-BF_projection_audit.xlsx",
                          sheet_name="Prefix_paths")
    path = sheet[sheet.phase == "full"]
    full = path.sort_values("K").groupby(["budget_kw", "alpha"], sort=True).tail(1)
    assert len(full) == 9 and (path[["upper_correction", "upper_hits"]] == 0).all().all()
    assert (path["S_plus_per_K"] == 0).all()
    fig, axes = plt.subplots(3, 3, figsize=(WIDTH, 4.45), sharex=True, sharey="row")
    fig.subplots_adjust(left=.126, right=.991, top=.91, bottom=.128, wspace=.19, hspace=.37)
    for col, budget in enumerate((350, 500, 650)):
        axes[0, col].set_title(f"{budget} kW", pad=6)
        for row, (key, label, scale) in enumerate([
            ("upper_correction", "Cumulative upper\ncorrection (W/node)", 1),
            ("upper_hits_rate", "Upper-bound\nhit rate (%)", 100),
            ("lower_hits_rate", "Lower-bound\nhit rate (%)", 100),
        ]):
            ax = axes[row, col]
            if col == 0:
                ax.set_ylabel(label)
            ax.text(.035, .90, f"({string.ascii_lowercase[3*row+col]})",
                    transform=ax.transAxes, va="top", fontweight="bold")
            for target, clr, ls, lw in zip((.01, .02, .05), ("#38566a", "#a42e34", "#638454"),
                                           ("-", "--", ":"), (1.8, 1.4, 1.2)):
                s = path[(path.budget_kw == budget) & (path.alpha == target)].sort_values("K")
                assert len(s) > 1 and s.K.is_unique and s.K.iloc[0] == 1
                ax.plot(s.K / 1e5, s[key] * scale, color=clr, ls=ls, lw=lw, label=f"{target:.0%}")
            ax.set_xlim(0, 6.2)
            ax.xaxis.set_major_locator(MultipleLocator(2))
            if row < 2:
                ax.set_ylim(-.27, .73)
                ax.set_yticks([0])
            else:
                ax.set_ylim(-4, 80)
                ax.set_yticks([0, 25, 50, 75])
            ax.grid(axis="y")
    axes[0, 2].legend(title="Risk target", loc="upper right", ncol=3, borderaxespad=.23,
                      columnspacing=.65, handlelength=1.4, fontsize=7.5, title_fontsize=7.5)
    fig.supxlabel("Active monitoring observations, K / 100,000", y=.035, fontsize=9)
    export(fig, "supp_S1_projection_prefix")


def plot_severity():
    book = load_workbook(WORKBOOK, data_only=True, read_only=True)
    try:
        datasets = [read_table(book[name]) for name in ("Primary", "Fixed interval")]
    finally:
        book.close()
    fig, axes = plt.subplots(4, 2, figsize=(WIDTH, 5.95), sharex=True, sharey="row")
    fig.subplots_adjust(left=.087, right=.984, top=.875, bottom=.136, wspace=.14, hspace=.25)
    xs = np.array([0, 1, 2, 3.55, 4.55, 5.55, 7.1, 8.1, 9.1])
    for col, (name, groups) in enumerate(zip(("Duration-normalized", "Fixed 20-second"), datasets)):
        axes[0, col].set_title(name, pad=6)
        for row, (label, metric, levels) in enumerate([
            ("P95 excess (kW)", 5, (0, 160, 40)),
            ("Max. excess (%)", 8, (0, 100, 25)),
            ("Trace duration (h)", 10, (0, 140, 35)),
            ("Longest run (points)", 13, (0, 800, 200)),
        ]):
            ax = axes[row, col]
            if col == 0:
                ax.set_ylabel(label)
            ax.text(.025, .95, f"({string.ascii_lowercase[2*row+col]})",
                    transform=ax.transAxes, va="top", fontweight="bold")
            for x in (2.775, 6.325):
                ax.axvline(x, color="#a6a6a6", lw=.55, ls="--")
            for i in (1, 2, 3, 4, 0):
                records = np.array([groups[c][POLICIES[i]] for c in CONFIGS])
                feasible = records[:, 0] <= np.array([a for _, a in CONFIGS])
                y = records[:, metric]
                assert y.min() >= levels[0] and y.max() <= levels[1]
                for valid in (True, False):
                    mask = feasible == valid
                    ax.scatter(xs[mask] + (i-2)*.18, y[mask], marker=MARKERS[i],
                               facecolors=COLORS[i] if valid else "none", edgecolors=COLORS[i],
                               s=16 if i == 0 else 11, linewidths=.85 if i == 0 else .65,
                               zorder=4 if i == 0 else 3)
            ax.set_ylim(*levels[:2])
            ax.yaxis.set_major_locator(MultipleLocator(levels[2]))
            ax.set_xlim(-.57, 9.67)
            ax.set_xticks(xs, ["1", "2", "5"] * 3)
            ax.grid(axis="y")
        ax = axes[-1, col]
        for i, budget in zip((1, 4, 7), (350, 500, 650)):
            ax.text(xs[i], -.36, f"{budget} kW", transform=ax.get_xaxis_transform(), ha="center")
    handles = [Line2D([], [], ls="", marker=m, color=c, markersize=5.2, label=p)
               for p, c, m in zip(POLICIES, COLORS, MARKERS)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.52, .992), ncol=5,
               handletextpad=.3, columnspacing=1.05)
    fig.supxlabel("Risk target (%) within each power budget", y=.019, fontsize=9)
    export(fig, "supp_S2_exceedance_severity")


if __name__ == "__main__":
    style()
    plot_projection()
    plot_severity()
