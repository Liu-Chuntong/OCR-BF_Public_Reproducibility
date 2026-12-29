"""Rerun the three Figure 4 policies and plot complete queue trajectories."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

import run_batch


DEST = Path(__file__).resolve().parents[1]
RUN = DEST / "results" / "queue_evolution_full_rerun"
SOURCE = DEST / "results" / "figure_source"
STEM = "28_queue_evolution_all_configs"
FIGURE = DEST / "figures" / (STEM + ".png")
METHODS = ["OCR-BF", "DPB-BF", "MIR-BF"]
SCENARIOS = [(b, a) for b in (350, 500, 650) for a in (.01, .02, .05)]
COLORS = {"OCR-BF": "#C62828", "DPB-BF": "#B09238", "MIR-BF": "#527CAC"}
STYLES = {"OCR-BF": "-", "DPB-BF": "--", "MIR-BF": "-."}
EPOCH = pd.Timestamp("2020-07-01", tz="UTC")
TEST_S = 31 * 86400.
FONT = "Times New Roman"
N_REPLAY = 165652
N_TEST = 123541
def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def paper_hashes():
    return {
        "batch_simulator.py": digest(DEST / "code" / "batch_simulator.py"),
        "full_metrics.csv": digest(DEST / "results" / "full_metrics.csv"),
    }


def tag(method, budget, alpha):
    return f"{method}_B{budget}_a{alpha:.2f}_phase"


def rerun():
    run_batch.RESULTS = RUN
    for index, (budget, alpha) in enumerate(SCENARIOS):
        for j, method in enumerate(METHODS):
            print(f"CASE {index * len(METHODS) + j + 1}/27", flush=True)
            run_batch.run_one(method, budget, alpha, "full", replay=0, search_budget=256)


def exact_queue(schedule):
    arrivals = (schedule.submit_time - EPOCH).dt.total_seconds().to_numpy(float)
    starts = schedule.start_s.to_numpy(float)
    finishes = schedule.finish_s.to_numpy(float)
    assert len(schedule) == N_REPLAY
    assert np.isfinite(starts).all() and np.all(starts >= arrivals)
    assert np.all(finishes >= starts)
    arrival_order = np.sort(arrivals)
    start_order = np.sort(starts)
    times = np.unique(np.r_[0., arrivals, starts, TEST_S, arrivals.max(), finishes.max()])
    queued = (np.searchsorted(arrival_order, times, side="right")
              - np.searchsorted(start_order, times, side="right"))
    assert np.all(queued >= 0) and queued[-1] == 0
    area = float(np.dot(queued[:-1], np.diff(times)))
    total_wait = float(np.sum(starts - arrivals))
    assert np.isclose(area, total_wait, rtol=1e-12, atol=.05)
    # Only redundant zero-change events are removed; every queue jump is retained.
    keep = np.r_[True, np.diff(queued) != 0]
    keep |= np.isin(times, [TEST_S, arrivals.max(), finishes.max()])
    return times[keep], queued[keep], area, arrivals, starts


def collect():
    rows, checks, frames, curves = [], [], [], {}
    for budget, alpha in SCENARIOS:
        for method in METHODS:
            case = tag(method, budget, alpha)
            path = RUN / "full" / "schedules" / (case + ".parquet")
            schedule = pd.read_parquet(path)
            original = pd.read_parquet(
                DEST / "results" / "full" / "schedules" / (case + ".parquet"),
                columns=["source_row", "start_s", "wait_s"])
            assert np.array_equal(schedule.source_row, original.source_row)
            start_difference = float(np.max(np.abs(schedule.start_s - original.start_s)))
            assert start_difference == 0
            assert int((schedule.role == "test").sum()) == N_TEST
            times, queued, area, arrivals, starts = exact_queue(schedule)
            archive = np.load(RUN / "full" / "telemetry" / (case + ".npz"))
            telemetry = pd.DataFrame(archive["values"], columns=archive["columns"].tolist())
            at_ticks = (np.searchsorted(np.sort(arrivals), telemetry.time_s, side="right")
                        - np.searchsorted(np.sort(starts), telemetry.time_s, side="right"))
            queue_difference = float(np.max(np.abs(at_ticks - telemetry.queued)))
            assert queue_difference == 0, (case, queue_difference)
            metrics = pd.read_csv(RUN / "full" / (case + "_metrics.csv"))
            test = metrics.loc[metrics.role == "test"].iloc[0]
            audit = json.loads((RUN / "full" / (case + "_audit.json")).read_text(encoding="utf-8"))
            last_arrival = float(arrivals.max())
            service_end = float(schedule.finish_s.max())
            test_overlap = np.maximum(0., np.diff(times)
                                      - np.maximum(0., TEST_S - times[:-1]))
            after_test_area = float(np.dot(queued[:-1], test_overlap))
            row = {
                "method": method, "budget_kw": budget, "alpha": alpha,
                "jobs_replay": len(schedule), "jobs_test": N_TEST,
                "exact_peak_queued_jobs": int(queued.max()),
                "minute_log_peak_queued_jobs": int(telemetry.queued.max()),
                "peak_queue_day": float(times[np.argmax(queued)] / 86400),
                "queue_at_test_start": int(queued[np.searchsorted(times, TEST_S)]),
                "queued_jobs_at_last_arrival": int(queued[np.searchsorted(times, last_arrival)]),
                "last_arrival_day": last_arrival / 86400,
                "last_job_start_day": float(starts.max() / 86400),
                "all_jobs_finished_day": service_end / 86400,
                "queue_drain_after_last_arrival_days": float((starts.max() - last_arrival) / 86400),
                "queue_area_job_hours": area / 3600,
                "post_test_queue_area_job_hours": after_test_area / 3600,
                "mean_test_wait_h": float(test.mean_wait_s / 3600),
                "risk_grid20s": float(test.risk_grid20s),
                "risk_target_met": bool(test.risk_grid20s <= alpha),
                "simulation_s": float(audit["elapsed_s"]),
                "schedule_sha256": digest(path),
            }
            rows.append(row)
            curves[(budget, alpha, method)] = (times / 86400, queued / 1000)
            frames.append(pd.DataFrame({
                "budget_kw": budget, "alpha": alpha, "method": method,
                "time_s": times, "queued_jobs": queued}))
            checks.append({
                "case": case, "max_start_difference_from_original_s": start_difference,
                "max_queue_difference_from_minute_telemetry": queue_difference,
                "queue_integral_minus_total_wait_s": area - float(schedule.wait_s.sum()),
                "complete_replay_jobs": len(schedule), "all_started": bool(audit["all_started"]),
                "independent_grid_checked": bool(audit["independent_grid_checked"]),
            })
    stats = pd.DataFrame(rows)
    stats.to_csv(SOURCE / (STEM + "_stats.csv"), index=False)
    pd.DataFrame(checks).to_csv(RUN / "reproduction_checks.csv", index=False)
    pd.concat(frames, ignore_index=True).to_parquet(
        SOURCE / (STEM + "_source.parquet"), index=False)
    gains = []
    for budget, alpha in SCENARIOS:
        frame = stats[(stats.budget_kw == budget) & np.isclose(stats.alpha, alpha)]
        main = frame[frame.method == "OCR-BF"].iloc[0]
        for reference in frame[frame.method != "OCR-BF"].itertuples():
            row = {"budget_kw": budget, "alpha": alpha, "reference": reference.method,
                   "reference_risk_target_met": reference.risk_target_met}
            for metric in ("exact_peak_queued_jobs", "queue_area_job_hours",
                           "mean_test_wait_h", "last_job_start_day", "all_jobs_finished_day"):
                base = getattr(reference, metric)
                row[metric + "_reduction_percent"] = 100 * (1 - main[metric] / base)
            gains.append(row)
    pd.DataFrame(gains).to_csv(SOURCE / (STEM + "_gains.csv"), index=False)
    return stats, curves, checks


def plot(stats, curves):
    font_path = font_manager.findfont(
        font_manager.FontProperties(family=FONT), fallback_to_default=False)
    plt.rcParams.update({
        "font.family": "serif", "font.serif": [FONT], "font.size": 12.2,
        "axes.labelsize": 12.2, "axes.titlesize": 12.2, "axes.linewidth": 1.5,
        "legend.fontsize": 12.2, "xtick.labelsize": 12.2, "ytick.labelsize": 12.2,
        "axes.unicode_minus": False, "path.simplify": False,
        "mathtext.fontset": "stix", "savefig.dpi": 300,
    })
    fig, axes = plt.subplots(3, 3, figsize=(7.16, 6.65), sharex=True, sharey="row")
    fig.subplots_adjust(left=.095, right=.993, bottom=.095, top=.963,
                        wspace=.11, hspace=.27)
    horizon = float(stats.all_jobs_finished_day.max())
    xmax = float(np.ceil(horizon / 20) * 20)
    legend_boxes, annotation_boxes = [], []
    ymax_by_budget = {}
    for budget in (350, 500, 650):
        largest = float(stats.loc[stats.budget_kw == budget, "exact_peak_queued_jobs"].max()) / 1000
        ymax_by_budget[budget] = largest * 1.14
    for index, ((budget, alpha), ax) in enumerate(zip(SCENARIOS, axes.flat)):
        for method in METHODS[1:] + METHODS[:1]:
            x, y = curves[(budget, alpha, method)]
            ax.step(x, y, where="post", color=COLORS[method], linestyle=STYLES[method],
                    lw=1.5 if method == "OCR-BF" else 1.,
                    alpha=1. if method == "OCR-BF" else .65,
                    zorder=5 if method == "OCR-BF" else 2, label=method)
        ymax = ymax_by_budget[budget]
        ax.set(xlim=(0., xmax), ylim=(0., ymax))
        ax.set_title(f"({chr(97 + index)}) {budget} kW, {alpha * 100:.0f}%",
                     loc="left", pad=5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=3))
        ax.tick_params(direction="out", width=1., length=3, pad=2)
        ax.grid(axis="y", color="#D7DBDF", linewidth=.45, alpha=.65)
        ax.set_axisbelow(True)
        ax.axvline(31., color="#596068", linestyle="--", linewidth=1., zorder=3)
        annotation = ax.annotate(
            "Test begins\nAugust 1", xy=(31., .16 * ymax), xycoords="data",
            xytext=(.045, .51 if index == 0 else .88), textcoords="axes fraction",
            fontsize=12.2, color="#353B40", ha="left", va="top",
            arrowprops={"arrowstyle": "->", "color": "#596068",
                        "linewidth": 1., "shrinkA": 3., "shrinkB": 2.},
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85, "pad": .2},
        )
        annotation_boxes.append((ax, annotation))
        for spine in ax.spines.values():
            spine.set_linewidth(1.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    order = [labels.index(method) for method in METHODS]
    legend = axes[0, 0].legend(
        [handles[i] for i in order], METHODS, loc="upper left", ncol=1,
        borderaxespad=.32, handlelength=1.5, handletextpad=.4,
        labelspacing=.15, frameon=True, facecolor="white", edgecolor="none", framealpha=.92)
    legend_boxes.append((axes[0, 0], legend))
    fig.supxlabel("Replay time (days since July 1)", fontsize=12.2, y=.005)
    fig.supylabel("Queued jobs (thousands)", fontsize=12.2, x=.002)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax, artist in legend_boxes:
        box, bounds = artist.get_window_extent(renderer), ax.get_window_extent(renderer)
        assert (box.x0 >= bounds.x0 and box.x1 <= bounds.x1
                and box.y0 >= bounds.y0 and box.y1 <= bounds.y1)
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=300, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    buffer.seek(0)
    image = Image.open(buffer).convert("RGB")
    content = np.any(np.asarray(image) < 250, axis=2)
    ys, xs = np.where(content)
    image = ImageOps.expand(image.crop((int(xs.min()), int(ys.min()),
                                       int(xs.max()) + 1, int(ys.max()) + 1)),
                            border=4, fill="white")
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    image.save(FIGURE, dpi=(300, 300))
    return {
        "font": FONT, "font_path": font_path, "minimum_font_pt": 12.2,
        "minimum_font_at_width_7_16in_pt": 12.2 * (7.16 * 300 / image.width),
        "pixel_dimensions": list(image.size), "dpi": 300,
        "panels": 9, "algorithms_per_panel": 3, "legend_inside_axes": True,
        "ivb_linewidth_pt": 1.5, "baseline_linewidth_pt": 1.,
        "axes_border_pt": 1.5, "common_x_axis": True,
        "common_y_axis_within_each_budget_row": True, "test_start_day": 31,
        "test_boundary_arrow_annotations": 9, "random_sampling": False,
        "curve_definition": "Exact right-continuous post-dispatch queue; all queue jumps retained.",
        "x_axis_end_day": xmax,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    before = paper_hashes()
    started = time.time()
    if not args.plot_only:
        rerun()
    stats, curves, checks = collect()
    audit = plot(stats, curves)
    after = paper_hashes()
    audit.update({
        "figure_conclusion": "Queue accumulation and clearance across all nine power/risk settings.",
        "stage": "postprocess_only" if args.plot_only else "rerun_and_postprocess",
        "elapsed_s": time.time() - started,
        "sum_case_simulation_seconds": float(stats.simulation_s.sum()),
        "complete_replay_cases": len(stats), "jobs_per_replay": N_REPLAY,
        "test_jobs_per_replay": N_TEST, "total_job_replays": N_REPLAY * len(stats),
        "methods": METHODS, "scenario_order": SCENARIOS,
        "all_reproduced_original_schedules": all(
            c["max_start_difference_from_original_s"] == 0 for c in checks),
        "all_queue_traces_match_minute_telemetry": all(
            c["max_queue_difference_from_minute_telemetry"] == 0 for c in checks),
        "all_independent_replay_audits_passed": all(
            c["all_started"] and c["independent_grid_checked"] for c in checks),
        "maximum_queue_integral_error_s": max(
            abs(c["queue_integral_minus_total_wait_s"]) for c in checks),
        "complete_queue_drain_included": True,
        "research_paper_files_modified": False,
        "paper_files_modified_by_this_script": False,
        "paper_snapshot_unchanged_during_plot": before == after,
        "paper_hashes_before_plot": before, "paper_hashes_after_plot": after,
        "script_sha256": digest(Path(__file__)),
        "runtime_mode": "CPU; frozen parameters; phase replay; search budget 256.",
        "replicates": "One deterministic complete workload replay per policy and scenario.",
    })
    (SOURCE / (STEM + "_audit.json")).write_text(json.dumps(audit, indent=2), encoding="utf-8")
    notes = (
        "# Full-setting queue evolution\n\n"
        "- Rows: 350, 500, and 650 kW. Columns: risk targets 1%, 2%, and 5%.\n"
        "- Policies match the original queue figure: OCR-BF, DPB-BF, MIR-BF.\n"
        "- Each case processes 42,111 calibration and 123,541 test jobs to completion.\n"
        "- Time zero is July 1, 2020 UTC. The annotated dashed line is August 1.\n"
        "- The complete queue-drain interval is included; zero queues are extended only "
        "until the last job finishes in that case.\n"
        "- Queue counts are reconstructed exactly at submission and start events, "
        "after simultaneous admissions. No smoothing or random downsampling is used.\n"
        "- Only redundant events with unchanged queue count are removed from plot source.\n"
        "- All minute telemetry values and original schedules are checked independently.\n"
        "- Exact queue peaks can exceed the peaks visible in minute-sampled telemetry.\n"
        "- Queue area equals the sum of waits of all replayed jobs; it includes calibration "
        "jobs and is distinct from mean waiting over test jobs only.\n"
        "- X limits are common to all panels; y limits are common within each budget row.\n"
        "- All policies are drawn regardless of risk feasibility; risk results are retained "
        "in the statistics file. Faster queue clearance alone does not establish risk feasibility.\n"
        "- No confidence interval or statistical significance is claimed for this deterministic trace.\n"
        "- Existing paper and primary experiment files are not modified.\n"
    )
    (SOURCE / (STEM + "_notes.md")).write_text(notes, encoding="utf-8")
    print("FIGURE", FIGURE, flush=True)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
