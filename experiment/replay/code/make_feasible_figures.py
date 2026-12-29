"""Draw waiting ECDF and queue evolution using only risk-feasible policies."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, MaxNLocator
import numpy as np
import pandas as pd

import run_batch
from d10_new_baselines import METHODS as EXTERNAL_METHODS, schedule


ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "artifacts" / "filtered_feasible_figures"
SCHEDULES = run_batch.RESULTS / "full" / "schedules"
FONT = "Times New Roman"
N_TEST = 123541
FLOOR_H = 1 / 3600
SCENARIOS = [(b, a) for b in (350, 500, 650) for a in (.01, .02, .05)]
DISPLAY = {
    "OCR-BF": "OCR-BF", "DPB-BF": "DPB-BF", "MIR-BF": "MIR-BF",
    "GLOBAL-RC20": "GLOBAL-RC20", "SCAR-RC20": "SCAR-RC20",
    "KS-Stretch": "KS-Stretch", "EASY-Fixed": "EASY-Fixed",
}
COLORS = {
    "OCR-BF": "#C62828", "DPB-BF": "#B09238", "MIR-BF": "#527CAC",
    "GLOBAL-RC20": "#39877A", "SCAR-RC20": "#927AAA",
    "KS-Stretch": "#222222", "EASY-Fixed": "#2E8B57",
}
STYLES = {
    "OCR-BF": "-", "DPB-BF": "--", "MIR-BF": "-.",
    "GLOBAL-RC20": ":", "SCAR-RC20": (0, (5, 2, 1, 2)),
    "KS-Stretch": (0, (2, 1)), "EASY-Fixed": (0, (6, 2)),
}
RISKS = {
    (350, .01): {"OCR-BF": .0095249586, "DPB-BF": .0099421608, "EASY-Fixed": .0033868734},
    (350, .02): {"OCR-BF": .0195988904, "DPB-BF": .0196014810, "MIR-BF": .0197498000,
                 "EASY-Fixed": .0094171038},
    (350, .05): {"OCR-BF": .0496115131, "DPB-BF": .0492061677, "MIR-BF": .0491912535,
                 "GLOBAL-RC20": .049134, },
    (500, .01): {"OCR-BF": .0097917599, "DPB-BF": .0098960214, "MIR-BF": .0098722911,
                 "EASY-Fixed": .0000072171},
    (500, .02): {"OCR-BF": .0177478638, "DPB-BF": .0176773237, "MIR-BF": .0176406246,
                 "GLOBAL-RC20": .015619, "SCAR-RC20": .015590, "KS-Stretch": .0121597470,
                 "EASY-Fixed": .0005060174},
    (500, .05): {"OCR-BF": .0358985083, "DPB-BF": .036019, "MIR-BF": .036147,
                 "GLOBAL-RC20": .023951, "SCAR-RC20": .025062},
    (650, .01): {"OCR-BF": .0097622754, "DPB-BF": .009368, "MIR-BF": .009415,
                 "GLOBAL-RC20": .006941, "SCAR-RC20": .006637},
    (650, .02): {"OCR-BF": .0142642966, "DPB-BF": .014139, "MIR-BF": .014161,
                 "GLOBAL-RC20": .011402, "SCAR-RC20": .011354},
    (650, .05): {"OCR-BF": .0284726041, "DPB-BF": .028340, "MIR-BF": .028349,
                 "GLOBAL-RC20": .019554, "SCAR-RC20": .019115,
                 "KS-Stretch": .025606},
}


def setup():
    RESULTS.mkdir(parents=True, exist_ok=True)
    font_manager.findfont(font_manager.FontProperties(family=FONT), fallback_to_default=False)
    plt.rcParams.update({
        "font.family": "serif", "font.serif": [FONT], "font.size": 9,
        "axes.labelsize": 10, "axes.titlesize": 10, "axes.linewidth": 1.4,
        "legend.fontsize": 7.8, "xtick.labelsize": 10, "ytick.labelsize": 10,
        "axes.unicode_minus": False, "path.simplify": False,
        "mathtext.fontset": "stix", "savefig.dpi": 300,
    })


def source_schedule(jobs, arrays, method, budget, alpha):
    if method in EXTERNAL_METHODS:
        starts, _, _ = schedule(method, budget, alpha, jobs, arrays)
        return jobs.source_row.to_numpy(), starts
    tag = f"{method}_B{budget}_a{alpha:.2f}_phase.parquet"
    d = pd.read_parquet(SCHEDULES / tag, columns=["source_row", "start_s"])
    return d.source_row.to_numpy(), d.start_s.to_numpy()


def test_waiting_ecdf(jobs, source_rows, starts):
    order = np.argsort(source_rows)
    source_rows = source_rows[order]
    starts = starts[order]
    pos = pd.Index(source_rows).get_indexer(jobs.source_row.to_numpy())
    assert np.all(pos >= 0)
    wait = starts[pos][jobs.role.eq("test").to_numpy()] - jobs.arrival_s.to_numpy()[jobs.role.eq("test").to_numpy()]
    wait = wait / 3600
    x, count = np.unique(np.maximum(wait, FLOOR_H), return_counts=True)
    return x, np.cumsum(count) / len(wait)


def figure1(jobs, arrays):
    curves = {}
    for budget, alpha in SCENARIOS:
        for method, risk in RISKS[(budget, alpha)].items():
            if risk <= alpha:
                curves[(budget, alpha, method)] = test_waiting_ecdf(
                    jobs, *source_schedule(jobs, arrays, method, budget, alpha)
                )
    fig, axes = plt.subplots(3, 3, figsize=(7.16, 6.05), sharex=True, sharey=True)
    fig.subplots_adjust(left=.075, right=.995, bottom=.082, top=.90, wspace=.12, hspace=.26)
    xmin, xmax = 1e-3, 1e3
    for idx, ((budget, alpha), ax) in enumerate(zip(SCENARIOS, axes.flat)):
        methods = list(RISKS[(budget, alpha)])
        methods = [m for m in methods if (budget, alpha, m) in curves]
        for method in methods[1:] + methods[:1]:
            x, y = curves[(budget, alpha, method)]
            ax.step(np.r_[FLOOR_H, x, xmax], np.r_[0, y, 1], where="post",
                    color=COLORS[method], linestyle=STYLES[method],
                    lw=1.5 if method == "OCR-BF" else 1.0,
                    alpha=1.0 if method == "OCR-BF" else .72,
                    label=DISPLAY[method])
        ax.set(xscale="log", xlim=(xmin, xmax), ylim=(0, 1.015))
        ax.set_title(f"({chr(97+idx)}) {budget} kW, {alpha*100:.0f}% target", loc="left", pad=5)
        ax.xaxis.set_major_locator(FixedLocator([1e-3, 1e-1, 1e1, 1e3]))
        ax.xaxis.set_major_formatter(LogFormatterMathtext())
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.tick_params(which="major", direction="out", width=.9, length=3.5, pad=2.5,
                       labelsize=10)
        ax.tick_params(which="minor", bottom=False)
        ax.grid(axis="y", color="#D7DBDF", linewidth=.45, alpha=.65)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_linewidth(1.4)
    present = list(dict.fromkeys(method for curve in curves for method in [curve[2]]))
    handles = [Line2D([0], [0], color=COLORS[m], linestyle=STYLES[m],
                      linewidth=1.65 if m == "OCR-BF" else 1.2)
               for m in present]
    labels = [DISPLAY[m] for m in present]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.52, .995),
               ncol=4, handlelength=2, handletextpad=.45, columnspacing=1.,
               labelspacing=.25, frameon=False)
    fig.supxlabel("Waiting time (h)", fontsize=10, y=.008)
    fig.supylabel("Cumulative job fraction", fontsize=10, x=.003)
    fig.savefig(RESULTS / "figure1_waiting_ecdf_feasible.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return curves


def exact_queue(jobs, source_rows, starts):
    order = np.argsort(source_rows)
    starts = starts[order]
    arrivals = jobs.arrival_s.to_numpy(float)
    runtime = jobs.run_time.to_numpy(float)
    finishes = starts + runtime
    arrival_order = np.sort(arrivals)
    start_order = np.sort(starts)
    times = np.unique(np.r_[0., arrivals, starts, 31*86400., arrivals.max(), finishes.max()])
    queued = (np.searchsorted(arrival_order, times, side="right")
              - np.searchsorted(start_order, times, side="right"))
    assert queued.min() >= 0 and queued[-1] == 0
    return times / 86400, queued / 1000


def figure3(jobs, arrays):
    budget, alpha = 350, .02
    methods = [m for m, r in RISKS[(budget, alpha)].items() if r <= alpha]
    curves = {m: exact_queue(jobs, *source_schedule(jobs, arrays, m, budget, alpha))
              for m in methods}
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    for method in methods[1:] + methods[:1]:
        x, y = curves[method]
        ax.step(x, y, where="post", color=COLORS[method], linestyle=STYLES[method],
                lw=1.6 if method == "OCR-BF" else 1.05,
                alpha=1.0 if method == "OCR-BF" else .75, label=DISPLAY[method])
    ax.axvline(31, color="#596068", linestyle="--", linewidth=1)
    ax.annotate("Test begins\nAugust 1", xy=(31, .2), xycoords="data",
                xytext=(.12, .48), textcoords="axes fraction", fontsize=8.5,
                arrowprops={"arrowstyle": "->", "color": "#596068", "linewidth": .9},
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85, "pad": .2})
    ax.set_xlim(0, max(x.max() for x, _ in curves.values()))
    ax.set_ylim(0, max(y.max() for _, y in curves.values()) * 1.12)
    ax.set_xlabel("Replay time (days since July 1)")
    ax.set_ylabel("Queued jobs (thousands)")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    ax.grid(axis="y", color="#D7DBDF", linewidth=.45, alpha=.65)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=.92)
    for spine in ax.spines.values():
        spine.set_linewidth(1.4)
    fig.tight_layout()
    fig.savefig(RESULTS / "figure3_queue_evolution_feasible.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return methods


def main():
    setup()
    jobs, arrays = run_batch.load(False, False)
    curves = figure1(jobs, arrays)
    methods = figure3(jobs, arrays)
    audit = {
        "risk_feasibility_source": "Table 2 risk values used to filter curves",
        "figure1_scenarios": len(SCENARIOS),
        "figure1_curves": {f"{b}_{a}": [m for (bb, aa, m) in curves if (bb, aa) == (b, a)]
                           for b, a in SCENARIOS},
        "figure3_scenario": "350 kW, 2%",
        "figure3_curves": methods,
        "font": FONT,
        "paper_modified": False,
    }
    (RESULTS / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
