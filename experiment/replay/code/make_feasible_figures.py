"""Draw waiting ECDF and queue evolution using only risk-feasible policies."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, MaxNLocator
import numpy as np
import pandas as pd

import run_batch
from d10_new_baselines import METHODS as EXTERNAL_METHODS, schedule


SCHEDULES = run_batch.RESULTS / "full" / "schedules"
N_TEST = 123541
FLOOR_H = 1 / 3600
MARKER_COUNT = 10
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
MARKERS = {
    "OCR-BF": "o", "DPB-BF": "s", "EASY-Fixed": "^", "MIR-BF": "D",
    "GLOBAL-RC20": "+", "SCAR-RC20": "x", "KS-Stretch": "v",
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
                 "KS-Stretch": .0285257558},
}


def source_schedule(jobs, arrays, method, budget, alpha, schedules=SCHEDULES):
    if method in EXTERNAL_METHODS:
        starts, _, _ = schedule(method, budget, alpha, jobs, arrays)
        return jobs.source_row.to_numpy(), starts
    tag = f"{method}_B{budget}_a{alpha:.2f}_phase.parquet"
    d = pd.read_parquet(schedules / tag, columns=["source_row", "start_s"])
    return d.source_row.to_numpy(), d.start_s.to_numpy()


def align_starts(jobs, source_rows, starts):
    index = pd.Index(source_rows)
    pos = index.get_indexer(jobs.source_row)
    if len(index) != len(jobs) or np.any(pos < 0):
        raise ValueError("Replay schedule does not cover the frozen job cohort")
    return np.asarray(starts)[pos]


def test_waiting_ecdf(jobs, source_rows, starts):
    starts = align_starts(jobs, source_rows, starts)
    test = jobs.role.eq("test").to_numpy()
    wait = (starts[test] - jobs.arrival_s.to_numpy()[test]) / 3600
    x, count = np.unique(np.maximum(wait, FLOOR_H), return_counts=True)
    return x, np.cumsum(count) / len(wait)


def load_wait_curves(jobs, arrays, schedules):
    curves = {}
    for budget, alpha in SCENARIOS:
        for method, risk in RISKS[(budget, alpha)].items():
            if risk <= alpha:
                curves[(budget, alpha, method)] = test_waiting_ecdf(
                    jobs, *source_schedule(jobs, arrays, method, budget, alpha, schedules)
                )
    return curves


def marker_style(method):
    highlight = method == "OCR-BF"
    return {
        "marker": MARKERS[method], "markersize": 3.8 if highlight else 3.5,
        "markerfacecolor": COLORS[method] if highlight else "white",
        "markeredgecolor": COLORS[method],
        "markeredgewidth": 0.72 if MARKERS[method] in "+x" else 0.63,
    }


def marker_positions(ax, x, y, phase, occupied):
    logx = np.log10(np.repeat(x, 2)[1:])
    stepy = np.repeat(y, 2)[:-1]
    xy = ax.transData.transform(np.column_stack((10**logx, stepy)))
    arclen = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    keep = np.r_[True, np.diff(arclen) > 0]
    arclen, logx, stepy, xy = arclen[keep], logx[keep], stepy[keep], xy[keep]
    left, right = np.log10(ax.get_xlim())
    lo = max(np.interp(left + .12, logx, arclen), np.interp(.025, stepy, arclen))
    hi = min(np.interp(right - .12, logx, arclen), np.interp(.98, stepy, arclen))
    if not hi > lo:
        raise ValueError("No visible nonterminal ECDF path for policy markers")

    chosen = []
    offsets = np.linspace(-.32, .32, 17)
    for index in range(MARKER_COUNT):
        fraction = np.clip(index + phase + offsets, .06, MARKER_COUNT - .06) / MARKER_COUNT
        positions = lo + (hi - lo) * fraction
        points = np.column_stack([np.interp(positions, arclen, dim) for dim in xy.T])
        neighbors = np.asarray(occupied + chosen)
        if neighbors.size:
            distance = np.min(np.linalg.norm(points[:, None, :] - neighbors, axis=2), axis=1)
            best = np.argmax(np.minimum(distance, 7.) - 5. * np.abs(offsets))
        else:
            best = offsets.size // 2
        chosen.append(points[best])
    occupied.extend(chosen)
    return ax.transData.inverted().transform(chosen).T


def waiting_figure(curves):
    fig, axes = plt.subplots(3, 3, figsize=(7.16, 5.88), sharex=True, sharey=True)
    fig.subplots_adjust(left=.088, right=.968, bottom=.105, top=.88, wspace=.19, hspace=.27)
    order = list(MARKERS)
    drawn = []
    for idx, ((budget, alpha), ax) in enumerate(zip(SCENARIOS, axes.flat)):
        ax.set(xscale="log", xlim=(1e-3, 1e3), ylim=(0, 1.018))
        ax.set_title(f"({chr(97 + idx)}) {budget} kW, {alpha:.0%} target", loc="left", pad=4)
        ax.xaxis.set_major_locator(FixedLocator([1e-3, 1e-1, 1e1, 1e3]))
        ax.xaxis.set_major_formatter(LogFormatterMathtext())
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.tick_params(which="major", direction="out", width=.8, length=3, pad=2.5)
        ax.tick_params(which="minor", bottom=False)
        ax.grid(axis="y", color="#d9dce0", linewidth=.42, alpha=.75)
        ax.set_axisbelow(True)
        for method in order[1:] + order[:1]:
            if (budget, alpha, method) not in curves:
                continue
            x, y = curves[budget, alpha, method]
            x, y = np.r_[FLOOR_H, x, max(x[-1], 1e3)], np.r_[0, y, 1]
            ax.step(x, y, where="post", color=COLORS[method], linestyle=STYLES[method],
                    lw=1.38 if method == "OCR-BF" else .92,
                    alpha=1 if method == "OCR-BF" else .85)
            drawn.append((budget, alpha, method, ax, x, y))

    handles = [Line2D([0], [0], color=COLORS[m], linestyle=STYLES[m],
                      linewidth=1.35 if m == "OCR-BF" else .95, **marker_style(m))
               for m in order]
    fig.legend(handles, order, loc="upper center", bbox_to_anchor=(.52, .982),
               ncol=4, handlelength=2.8, handletextpad=.55, columnspacing=1.15,
               labelspacing=.35, fontsize=8, frameon=False)
    fig.supxlabel("Waiting time (h)", fontsize=10, y=.025)
    fig.supylabel("Cumulative job fraction", fontsize=10, x=.018)
    fig.canvas.draw()

    records = []
    occupied = {ax: [] for ax in axes.flat}
    phase = dict(zip(order, (.48, .20, .72, .35, .63, .85, .12)))
    for budget, alpha, method, ax, x, y in sorted(
        drawn, key=lambda item: (item[0], item[1], order.index(item[2]))
    ):
        mx, my = marker_positions(ax, x, y, phase[method], occupied[ax])
        assert len(set(zip(mx, my))) == MARKER_COUNT
        assert np.all((mx > 1e-3) & (mx < 1e3) & (my > 0) & (my < 1))
        ax.plot(mx, my, linestyle="none", zorder=6 if method == "OCR-BF" else 5,
                **marker_style(method))
        records.extend((budget, alpha, method, i, px, py)
                       for i, (px, py) in enumerate(zip(mx, my), start=1))
    return fig, pd.DataFrame(records, columns=[
        "budget_kw", "risk_target", "policy", "marker_number", "display_wait_h",
        "cumulative_job_fraction",
    ])


def exact_queue(jobs, source_rows, starts):
    starts = align_starts(jobs, source_rows, starts)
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


def queue_figure(jobs, arrays, schedules):
    budget, alpha = 350, .02
    methods = [m for m, r in RISKS[(budget, alpha)].items() if r <= alpha]
    curves = {m: exact_queue(jobs, *source_schedule(jobs, arrays, m, budget, alpha, schedules))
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
    ax.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white",
              edgecolor="none", framealpha=.92)
    ax.tick_params(labelsize=10)
    ax.xaxis.label.set_size(10)
    ax.yaxis.label.set_size(10)
    for spine in ax.spines.values():
        spine.set_linewidth(1.4)
    fig.tight_layout()
    return fig, curves


if __name__ == "__main__":
    from plot_paper_figures import main

    main(default_figures=(2, 4))
