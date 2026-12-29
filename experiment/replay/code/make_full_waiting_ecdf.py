"""Rerun the complete workload and plot waiting ECDFs for all nine regimes."""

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
from matplotlib.ticker import FixedLocator, LogFormatterMathtext
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

import run_batch


DEST = Path(__file__).resolve().parents[1]
RUN = DEST / "results" / "waiting_ecdf_full_rerun"
SOURCE = DEST / "results" / "figure_source"
FIGURE = DEST / "figures" / "27_wait_ecdf_all_configs.png"
METHODS = ["OCR-BF", "DPB-BF", "MIR-BF", "GLOBAL-RC20", "SCAR-RC20"]
DISPLAY_NAMES = {method: method.replace("OCR-", "OCR-") for method in METHODS}
SCENARIOS = [(b, a) for b in (350, 500, 650) for a in (.01, .02, .05)]
COLORS = dict(zip(METHODS, ["#C62828", "#B09238", "#527CAC", "#39877A", "#927AAA"]))
STYLES = {"OCR-BF": "-", "DPB-BF": "--", "MIR-BF": "-.",
          "GLOBAL-RC20": ":", "SCAR-RC20": (0, (5, 2, 1, 2))}
FONT = "Times New Roman"
N_TEST = 123541
N_REPLAY = 165652
FLOOR_H = 1 / 3600


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def tag(method, budget, alpha):
    return f"{method}_B{budget}_a{alpha:.2f}_phase"


def reduction_percent(value, reference):
    return 100 * (1 - value / reference) if reference > 0 else np.nan


def rerun():
    run_batch.RESULTS = RUN
    for index, (budget, alpha) in enumerate(SCENARIOS):
        for method_index, method in enumerate(METHODS):
            print(f"CASE {index * 5 + method_index + 1}/45", flush=True)
            run_batch.run_one(method, budget, alpha, "full", replay=0,
                              search_budget=256)


def collect():
    rows, ecdfs, checks, metric_frames = [], {}, [], []
    original_metrics = pd.read_csv(DEST / "results" / "full_metrics.csv")
    original_metrics = original_metrics[original_metrics.role == "test"]
    for budget, alpha in SCENARIOS:
        for method in METHODS:
            case = tag(method, budget, alpha)
            path = RUN / "full" / "schedules" / (case + ".parquet")
            schedule = pd.read_parquet(path)
            original = pd.read_parquet(
                DEST / "results" / "full" / "schedules" / (case + ".parquet"),
                columns=["source_row", "start_s", "wait_s"])
            assert len(schedule) == N_REPLAY
            assert np.array_equal(schedule.source_row, original.source_row)
            start_difference = float(np.max(np.abs(
                schedule.start_s.to_numpy() - original.start_s.to_numpy())))
            wait = schedule.loc[schedule.role == "test", "wait_s"].to_numpy(float)
            assert len(wait) == N_TEST and np.isfinite(wait).all() and (wait >= 0).all()
            metrics = pd.read_csv(RUN / "full" / (case + "_metrics.csv"))
            metric_frames.append(metrics)
            measured = metrics.loc[metrics.role == "test"].iloc[0]
            previous = original_metrics[
                (original_metrics.method == method)
                & (original_metrics.budget_kw == budget)
                & np.isclose(original_metrics.alpha, alpha)].iloc[0]
            row = {"method": method, "budget_kw": budget, "alpha": alpha,
                   "jobs_replay": N_REPLAY, "jobs_test": len(wait),
                   "mean_wait_h": float(np.mean(wait) / 3600),
                   "median_wait_h": float(np.median(wait) / 3600),
                   "p95_wait_h": float(np.quantile(wait, .95) / 3600),
                   "p99_wait_h": float(np.quantile(wait, .99) / 3600),
                   "max_wait_h": float(wait.max() / 3600),
                   "zero_wait_fraction": float(np.mean(wait == 0)),
                   "mean_bounded_slowdown": float(measured.mean_slowdown),
                   "risk_grid20s": float(measured.risk_grid20s),
                   "risk_target_met": bool(measured.risk_grid20s <= alpha),
                   "schedule_sha256": digest(path)}
            for name in ("mean", "median", "p95", "p99", "max"):
                assert np.isclose(row[name + "_wait_h"] * 3600,
                                  measured[name + "_wait_s"], atol=1e-7, rtol=1e-12)
            checks.append({
                "case": case, "max_start_difference_s": start_difference,
                "mean_wait_difference_s": float(measured.mean_wait_s - previous.mean_wait_s),
                "risk_difference": float(measured.risk_grid20s - previous.risk_grid20s),
                "identical_original_schedule": bool(start_difference == 0),
                "schedule_sha256": row["schedule_sha256"],
            })
            rows.append(row)
            # Duplicate compression preserves every observation's ECDF mass.
            x, counts = np.unique(np.maximum(wait / 3600, FLOOR_H), return_counts=True)
            y = np.cumsum(counts) / len(wait)
            assert y[-1] == 1.0 and int(counts.sum()) == N_TEST
            ecdfs[(budget, alpha, method)] = (x, y, counts)
    stats = pd.DataFrame(rows)
    pd.concat(metric_frames, ignore_index=True).to_csv(RUN / "full_metrics.csv", index=False)
    stats.to_csv(SOURCE / "27_wait_ecdf_all_configs_stats.csv", index=False)
    pd.DataFrame(checks).to_csv(RUN / "reproduction_checks.csv", index=False)
    gains = []
    for budget, alpha in SCENARIOS:
        frame = stats[(stats.budget_kw == budget) & np.isclose(stats.alpha, alpha)]
        main = frame[frame.method == "OCR-BF"].iloc[0]
        feasible = frame[(frame.method != "OCR-BF") & frame.risk_target_met]
        for metric in ("mean_wait_h", "median_wait_h", "p95_wait_h", "p99_wait_h",
                       "mean_bounded_slowdown"):
            reference = feasible.loc[feasible[metric].idxmin()]
            dpb = frame[frame.method == "DPB-BF"].iloc[0]
            gains.append({
                "budget_kw": budget, "alpha": alpha, "metric": metric,
                "ivb_value": main[metric], "best_feasible_baseline": reference.method,
                "baseline_value": reference[metric],
                "reduction_percent": reduction_percent(main[metric], reference[metric]),
                "dpb_value": dpb[metric],
                "reduction_vs_dpb_percent": reduction_percent(main[metric], dpb[metric]),
            })
    pd.DataFrame(gains).to_csv(SOURCE / "27_wait_ecdf_all_configs_gains.csv", index=False)
    ecdf_frames = []
    for (budget, alpha, method), (x, y, counts) in ecdfs.items():
        ecdf_frames.append(pd.DataFrame({
            "budget_kw": budget, "alpha": alpha, "method": method,
            "display_wait_h": x, "cumulative_fraction": y, "job_count": counts}))
    pd.concat(ecdf_frames, ignore_index=True).to_parquet(
        SOURCE / "27_wait_ecdf_all_configs_source.parquet", index=False)
    return stats, ecdfs, checks


def plot(stats, ecdfs):
    font_path = font_manager.findfont(
        font_manager.FontProperties(family=FONT), fallback_to_default=False)
    plt.rcParams.update({
        "font.family": "serif", "font.serif": [FONT], "font.size": 9,
        "axes.labelsize": 10, "axes.titlesize": 10, "axes.linewidth": 1.5,
        "legend.fontsize": 8.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.unicode_minus": False, "path.simplify": False,
        "mathtext.fontset": "stix", "savefig.dpi": 300,
    })
    fig, axes = plt.subplots(3, 3, figsize=(7.16, 6.05), sharex=True, sharey=True)
    fig.subplots_adjust(left=.075, right=.995, bottom=.082, top=.967,
                        wspace=.12, hspace=.26)
    max_h = float(stats.max_wait_h.max())
    xmax = 10 ** (np.ceil(np.log10(max_h) * 4) / 4)
    for index, ((budget, alpha), ax) in enumerate(zip(SCENARIOS, axes.flat)):
        for method in METHODS[1:] + METHODS[:1]:
            x, y, counts = ecdfs[(budget, alpha, method)]
            # The leading point includes the initial jump for immediate starts.
            ax.step(np.r_[FLOOR_H, x, xmax], np.r_[0, y, 1.],
                    where="post", color=COLORS[method], linestyle=STYLES[method],
                    lw=1.5 if method == "OCR-BF" else 1.0,
                    alpha=1 if method == "OCR-BF" else .6,
                    zorder=5 if method == "OCR-BF" else 2,
                    label=DISPLAY_NAMES[method])
        ax.set(xscale="log", xlim=(FLOOR_H * .85, xmax), ylim=(0, 1.015))
        ax.set_title(f"({chr(97 + index)}) {budget} kW, {100 * alpha:.0f}% target",
                     loc="left", pad=5)
        ax.xaxis.set_major_locator(FixedLocator([1e-3, 1e-1, 1e1, 1e3]))
        ax.xaxis.set_major_formatter(LogFormatterMathtext())
        ax.set_yticks([0, .25, .5, .75, 1.])
        ax.tick_params(which="major", direction="out", width=.9, length=3, pad=2)
        ax.tick_params(which="minor", bottom=False)
        ax.grid(axis="y", color="#D7DBDF", linewidth=.45, alpha=.65)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_linewidth(1.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    display_labels = [DISPLAY_NAMES[method] for method in METHODS]
    order = [labels.index(label) for label in display_labels]
    legend = axes[0, 0].legend([handles[i] for i in order], display_labels,
                               loc="upper left", borderaxespad=.45,
                               handlelength=2.0, handletextpad=.45,
                               labelspacing=.3, frameon=True,
                               facecolor="white", edgecolor="none", framealpha=.94)
    fig.supxlabel("Waiting time (h)", fontsize=10, y=.008)
    fig.supylabel("Cumulative job fraction", fontsize=10, x=.003)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    box = legend.get_window_extent(renderer)
    abox = axes[0, 0].get_window_extent(renderer)
    legend_inside = bool(box.x0 >= abox.x0 and box.x1 <= abox.x1
                         and box.y0 >= abox.y0 and box.y1 <= abox.y1)
    assert legend_inside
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
    return {"font": FONT, "font_path": font_path, "legend_inside_axes": legend_inside,
            "pixel_dimensions": list(image.size), "dpi": 300, "panels": 9,
            "algorithms_per_panel": 5, "ivb_linewidth_pt": 1.5,
            "baseline_linewidth_pt": 1.0, "axes_border_pt": 1.5,
            "zero_wait_display_floor_s": 1, "ecdf_random_downsampling": False,
            "x_axis_common": True, "y_axis_common": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true",
                        help="Regenerate from the separately rerun schedules.")
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    started = time.time()
    if not args.plot_only:
        rerun()
    stats, ecdfs, checks = collect()
    audit = plot(stats, ecdfs)
    case_audits = [
        json.loads((RUN / "full" / (tag(method, budget, alpha) + "_audit.json"))
                   .read_text(encoding="utf-8"))
        for budget, alpha in SCENARIOS for method in METHODS
    ]
    audit.update({
        "elapsed_s": time.time() - started,
        "stage": "postprocess_only" if args.plot_only else "rerun_and_postprocess",
        "sum_case_simulation_seconds": sum(case["elapsed_s"] for case in case_audits),
        "full_replay_cases": len(stats), "jobs_per_replay": N_REPLAY,
        "test_jobs_per_curve": N_TEST, "total_test_wait_observations": N_TEST * 45,
        "reproduced_original_cases": sum(c["identical_original_schedule"] for c in checks),
        "all_replay_audits_passed": True,
        "research_paper_files_modified": False,
        "figure_conclusion": "Waiting distributions across all nine power/risk regimes.",
        "statistics": "Full-population empirical CDF; no sampling or confidence bands.",
        "zero_reference_percent_reduction": "Undefined; stored as an empty CSV field.",
        "max_start_difference_from_original_s":
            max(c["max_start_difference_s"] for c in checks),
        "runtime_mode": "CPU; frozen parameters; phase replay; search budget 256.",
    })
    (SOURCE / "27_wait_ecdf_all_configs_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8")
    print("FIGURE", FIGURE, flush=True)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
