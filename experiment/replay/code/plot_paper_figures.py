import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

import run_batch
from independent_power import grid_power
from make_feasible_figures import (
    EXTERNAL_METHODS, FLOOR_H, MARKER_COUNT, N_TEST, RISKS, align_starts,
    load_wait_curves, queue_figure, waiting_figure,
)
from paper_config import PRIMARY, ROOT


OUTPUT = ROOT / "artifacts" / "paper_figures"
DAY = 86400
BOUNDARY_S = (run_batch.TEST - run_batch.EPOCH).total_seconds()
TEST_DAY = BOUNDARY_S / DAY
STEP_S = PRIMARY["monitor_interval_seconds"]
FIGURE_NAMES = {
    2: "Fig2_waiting_ecdf_markers",
    3: "Fig3_margin_with_exceedances",
    4: "Fig4_queue_evolution",
    5: "Fig5_innovation_exposure",
}
BUDGETS = (350, 500, 650)
FEEDBACK_BUDGET = 500
TARGET = .02
EXPOSURE_PRICE_TOL = 1e-6


def tag(method, budget, target):
    return f"{method}_B{budget}_a{target:.2f}_phase"


def check_replay_outputs(replay_dir, figures):
    needed = set()
    if 2 in figures or 4 in figures:
        cases = RISKS if 2 in figures else {(350, TARGET): RISKS[350, TARGET]}
        for (budget, target), risks in cases.items():
            needed.update(replay_dir / "schedules" / (tag(method, budget, target) + ".parquet")
                          for method, risk in risks.items()
                          if risk <= target and method not in EXTERNAL_METHODS)
    if 3 in figures:
        needed.add(replay_dir / "schedules" / (tag("OCR-BF", FEEDBACK_BUDGET, TARGET) + ".parquet"))
    budgets = BUDGETS if 5 in figures else ((FEEDBACK_BUDGET,) if 3 in figures else ())
    needed.update(replay_dir / "telemetry" / (tag("OCR-BF", budget, TARGET) + ".npz")
                  for budget in budgets)
    missing = sorted(path for path in needed if not path.is_file())
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} required primary replay files are missing (first: {missing[0]}). "
            "Run python experiment/replay/code/run_primary_grid.py before plotting, "
            "or pass --replay-results pointing to existing primary replay results."
        )


def telemetry(replay_dir, budget):
    path = replay_dir / "telemetry" / (tag("OCR-BF", budget, TARGET) + ".npz")
    with np.load(path) as archived:
        return pd.DataFrame(archived["values"], columns=archived["columns"])


def feedback_data(replay_dir, jobs, arrays):
    margin = telemetry(replay_dir, FEEDBACK_BUDGET)
    path = replay_dir / "schedules" / (tag("OCR-BF", FEEDBACK_BUDGET, TARGET) + ".parquet")
    schedule = pd.read_parquet(path, columns=["source_row", "start_s"])
    starts = align_starts(jobs, schedule.source_row, schedule.start_s)
    power, used = grid_power(starts, arrays[1], arrays[3], *arrays[7:10], 0)

    index = (margin.time_s.to_numpy() / STEP_S).astype(int)
    np.testing.assert_array_equal(index * STEP_S, margin.time_s)
    np.testing.assert_allclose(margin.power_w, power[index], atol=1e-6, rtol=0)
    np.testing.assert_array_equal(margin.nodes, used[index])
    active = used > 0
    exceed = active & (power > FEEDBACK_BUDGET * 1000)
    np.testing.assert_array_equal(margin.exceeded.astype(bool), exceed[index])

    seconds = np.arange(len(power)) * STEP_S
    test = seconds >= BOUNDARY_S
    test_k, test_n = int(np.count_nonzero(active & test)), int(np.count_nonzero(exceed & test))
    reference = pd.read_csv(ROOT / "reference" / "table2_ocrbf.csv")
    expected = reference.loc[(reference.budget_kw == FEEDBACK_BUDGET)
                             & (reference.alpha == TARGET), "R_K_percent"].item()
    np.testing.assert_allclose(100 * test_n / test_k, expected, atol=1e-10, rtol=0)
    events = pd.DataFrame({
        "time_s": seconds[exceed], "replay_day": seconds[exceed] / DAY,
        "power_kw": power[exceed] / 1000, "in_test_through_queue_drain": test[exceed],
    })
    return margin, events, {
        "budget_kw": FEEDBACK_BUDGET, "risk_target": TARGET, "monitoring_period_s": STEP_S,
        "full_active_readings": int(active.sum()), "full_exceeding_readings": len(events),
        "test_active_readings": test_k, "test_exceeding_readings": test_n,
        "test_exceedance_rate": test_n / test_k,
    }


def feedback_figure(margin, events):
    fig, (ax, rug) = plt.subplots(
        2, 1, figsize=(3.55, 2.62), sharex=True,
        gridspec_kw={"height_ratios": [5, .85], "hspace": .05},
    )
    fig.subplots_adjust(left=.205, right=.97, bottom=.175, top=.945)
    line, boundary, event = "#327e72", "#555a60", "#aa322d"
    ax.plot(margin.time_s / DAY, margin.price_w_per_node, color=line, lw=1.05)
    ax.set(xlim=(-1.5, 120), ylim=(-550, 2780), ylabel="Power margin\n(W/effective node)")
    ax.set_yticks([0, 1000, 2000])
    ax.yaxis.set_minor_locator(MultipleLocator(500))
    ax.grid(axis="y", color="#dce0e2", linewidth=.42)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", which="both", bottom=False)
    ax.annotate("Test begins Aug. 1", (TEST_DAY, 1900), xytext=(44, 2240),
                fontsize=8, color=boundary,
                arrowprops={"arrowstyle": "->", "color": boundary, "lw": .65})
    for axis in (ax, rug):
        axis.axvline(TEST_DAY, linestyle=(0, (4, 2)), color=boundary, lw=.85, zorder=4)

    rug.set_facecolor("#fbf1ef")
    rug.eventplot(events.replay_day.to_numpy(), lineoffsets=.49, linelengths=.62,
                  colors=[event], linewidths=.36, alpha=.52, zorder=3)
    rug.set(ylim=(0, 1), yticks=[], xlabel="Replay time (days since July 1)")
    rug.set_ylabel("Power\n> 500 kW", rotation=0, va="center", ha="right", fontsize=7.5)
    rug.yaxis.set_label_coords(-.045, .5)
    rug.set_xticks([0, 20, 40, 60, 80, 100, 120])
    return fig


def exposure_data(replay_dir):
    frames = []
    for budget in BUDGETS:
        d = telemetry(replay_dir, budget)
        valid = (d.nodes > 0) & (d.price_w_per_node.abs() > EXPOSURE_PRICE_TOL)
        d = d.loc[valid].copy()
        ratio = d.price_margin_w / d.price_w_per_node / d.nodes
        if d.empty or not np.isfinite(ratio).all():
            raise ValueError(f"Invalid power-variation scale records for {budget} kW")
        frames.append(pd.DataFrame({
            "time_s": d.time_s, "budget_kw": budget, "nodes": d.nodes,
            "effective_exposure_ratio": ratio,
        }))
    return pd.concat(frames, ignore_index=True)


def exposure_figure(states):
    fig, ax = plt.subplots(figsize=(3.45, 2.60))
    fig.subplots_adjust(left=.17, right=.98, bottom=.23, top=.97)
    for budget, color in zip(BUDGETS, ("#bd4a3a", "#527cac", "#39877a")):
        ratio = np.sort(states.loc[states.budget_kw == budget, "effective_exposure_ratio"])
        ax.step(ratio, np.arange(1, len(ratio) + 1) / len(ratio), where="post",
                color=color, lw=1.5, label=f"{budget} kW")
    reference = "#50565b"
    ax.axvline(1, color=reference, linestyle="--", lw=1.2)
    ax.annotate("Fixed scale factor\n= 1", (1, .65), xytext=(.43, .46),
                textcoords="axes fraction", fontsize=9, color=reference,
                arrowprops={"arrowstyle": "->", "color": reference, "lw": .9})
    ax.set(xlabel="Aggregate power-variation scale / active nodes",
           ylabel="Cumulative state fraction", ylim=(0, 1.01),
           xticks=[0, 2, 4, 6, 8], yticks=[0, .5, 1])
    ax.legend(loc="lower right")
    return fig


def save(fig, output, number):
    stem = FIGURE_NAMES[number]
    framing = {"bbox_inches": "tight", "pad_inches": .04} if number in (4, 5) else {}
    for ext in ("svg", "pdf", "png"):
        fig.savefig(output / f"{stem}.{ext}", dpi=600, facecolor="white", **framing)
    plt.close(fig)


def main(default_figures=(2, 3, 4, 5)):
    parser = argparse.ArgumentParser(
        description="Draw manuscript Figures 2-5 from the primary PM100 replays.")
    parser.add_argument("--figures", nargs="+", type=int, choices=tuple(FIGURE_NAMES),
                        default=default_figures)
    parser.add_argument("--replay-results", type=Path, default=run_batch.RESULTS,
                        help="Replay results directory containing the full/ subdirectory.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    figures = set(args.figures)
    replay_dir = args.replay_results / "full"
    try:
        check_replay_outputs(replay_dir, figures)
        if figures & {2, 3, 4}:
            jobs, arrays = run_batch.load()
            if int(jobs.role.eq("test").sum()) != N_TEST or len(jobs) != 165652:
                raise ValueError("Expected the frozen PM100 calibration and test cohorts")
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 9,
        "mathtext.fontset": "stix", "axes.labelsize": 9, "axes.titlesize": 9,
        "axes.linewidth": .88, "legend.frameon": False, "axes.unicode_minus": False,
    })
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    schedules = replay_dir / "schedules"

    if 2 in figures:
        curves = load_wait_curves(jobs, arrays, schedules)
        fig, markers = waiting_figure(curves)
        save(fig, output, 2)
        markers.to_csv(output / "fig2_marker_positions.csv", index=False)
        print(f"Figure 2: {len(curves)} curves, {MARKER_COUNT} markers per curve; "
              f"{N_TEST:,} jobs per curve; display floor {FLOOR_H * 3600:g} s.")
    if 3 in figures:
        margin, events, stats = feedback_data(replay_dir, jobs, arrays)
        save(feedback_figure(margin, events), output, 3)
        events.to_csv(output / "fig3_exceedance_events.csv", index=False)
        (output / "fig3_exceedance_counts.json").write_text(
            json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        print(f"Figure 3: {len(events):,} exceedance readings, "
              f"{stats['test_exceeding_readings']:,} from test start through drain.")
    if 4 in figures:
        fig, curves = queue_figure(jobs, arrays, schedules)
        save(fig, output, 4)
        peaks = pd.DataFrame({"policy": list(curves),
                              "peak_queued_jobs": [round(y.max() * 1000) for _, y in curves.values()]})
        peaks.to_csv(output / "fig4_peak_queue.csv", index=False)
        print("Figure 4: peak queue sizes by policy:", dict(peaks.itertuples(index=False, name=None)))
    if 5 in figures:
        states = exposure_data(replay_dir)
        save(exposure_figure(states), output, 5)
        states.to_parquet(output / "fig5_exposure_states.parquet", index=False)
        print("Figure 5: logged states by budget:", states.groupby("budget_kw").size().to_dict())


if __name__ == "__main__":
    main()
