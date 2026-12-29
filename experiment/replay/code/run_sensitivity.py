"""Full-data one-factor-at-a-time sensitivity analysis for OCR-BF."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
REPRO = WORKSPACE / "experiment"
CODE = REPRO / "code"
EXPERIMENT_CODE = REPRO / "replay" / "code"
OUT = HERE / "results"
FIGURES = HERE / "figures"

sys.path.insert(0, str(CODE))
sys.path.insert(0, str(EXPERIMENT_CODE))
import run_batch  # noqa: E402
from run_experiments import EPOCH, TEST, metric_rows  # noqa: E402


BUDGETS = (350, 500, 650)
TARGETS = (0.01, 0.02, 0.05)
BASE_GAIN = {350: 2.0, 500: 2.0, 650: 0.5}
ETA_FACTORS = (0.25, 0.5, 1.0, 2.0, 4.0)
WINDOWS = (16, 32, 64, 128)
EXPANSIONS = (64, 128, 256, 512, 1024)
PARAMETER_LEVELS = {
    "feedback_gain_factor": ETA_FACTORS,
    "candidate_window": WINDOWS,
    "search_expansions": EXPANSIONS,
}


def set_parameter_ticks(ax: plt.Axes, parameter: str) -> None:
    levels = PARAMETER_LEVELS[parameter]
    ax.set_xticks(levels)
    ax.set_xticklabels([f"{value:g}" for value in levels])
    ax.tick_params(axis="x", labelrotation=25)
    for label in ax.get_xticklabels():
        label.set_ha("right")


def run_grid() -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs, arrays = run_batch.load(calibration=False, smoke=False)
    expected_jobs = 165_652
    if len(jobs) != expected_jobs or set(jobs.role.unique()) != {"calibration", "test"}:
        raise RuntimeError(
            f"Unexpected replay workload: {len(jobs)} jobs, roles={jobs.role.unique()}"
        )

    rows: list[dict] = []
    total = sum(len(v) for v in PARAMETER_LEVELS.values()) * len(BUDGETS) * len(TARGETS)
    case = 0
    boundary = (TEST - EPOCH).total_seconds()
    final_arrival = float(jobs.arrival_s.max())

    for parameter, levels in PARAMETER_LEVELS.items():
        for level in levels:
            for budget in BUDGETS:
                for target in TARGETS:
                    case += 1
                    gain = BASE_GAIN[budget] * level if parameter == "feedback_gain_factor" else BASE_GAIN[budget]
                    window = level if parameter == "candidate_window" else 64
                    search_budget = level if parameter == "search_expansions" else 256
                    print(
                        f"[{case}/{total}] {parameter}={level}; "
                        f"budget={budget} kW, target={target:.0%}",
                        flush=True,
                    )
                    started = time.time()
                    result, _ = run_batch.invoke(
                        "OCR-BF",
                        jobs,
                        arrays,
                        budget,
                        target,
                        replay=0,
                        search_budget=int(search_budget),
                        gain_override=float(gain),
                        candidate_window=int(window),
                    )
                    starts, _, stats, launches, diag, _, _, solver = result
                    elapsed = time.time() - started
                    audit = run_batch.independent_audit(starts, jobs)
                    counts, peak, _ = run_batch.reconstruct_grid(
                        starts,
                        arrays[1],
                        arrays[3],
                        arrays[7],
                        arrays[8],
                        arrays[9],
                        budget * 1000.0,
                        boundary,
                        final_arrival,
                        0,
                    )
                    if len(starts) != expected_jobs or not np.array_equal(counts, stats[:, 8:10]):
                        raise AssertionError(
                            f"Independent replay audit failed for "
                            f"{parameter}={level}, B={budget}, alpha={target}"
                        )
                    metric = metric_rows(
                        "OCR-BF",
                        budget * 1000.0,
                        target,
                        starts,
                        jobs,
                        stats,
                        launches,
                        diag,
                        elapsed,
                        "phase",
                    )
                    test = next(row for row in metric if row["role"] == "test")
                    rows.append(
                        {
                            "parameter": parameter,
                            "level": level,
                            "budget_kw": budget,
                            "risk_target": target,
                            "gain_w_per_effective_node": gain,
                            "candidate_window": window,
                            "search_expansions": search_budget,
                            **test,
                            "jobs_verified": audit["jobs_checked"],
                            "independent_peak_nodes": audit["peak_nodes_independent"],
                            "independent_peak_power_kw": peak / 1000.0,
                            "solver_calls": int(solver[0]),
                            "solver_expansions": int(solver[4]),
                        }
                    )
                    del result, starts, stats, counts
                    pd.DataFrame(rows).to_csv(OUT / "sensitivity_raw.csv", index=False)

    return pd.DataFrame(rows)


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    baseline = raw[
        ((raw.parameter == "feedback_gain_factor") & (raw.level == 1.0))
        | ((raw.parameter == "candidate_window") & (raw.level == 64))
        | ((raw.parameter == "search_expansions") & (raw.level == 256))
    ][["parameter", "budget_kw", "risk_target", "mean_wait_s", "mean_slowdown"]].copy()
    baseline = baseline.rename(
        columns={"mean_wait_s": "baseline_wait_s", "mean_slowdown": "baseline_slowdown"}
    )
    data = raw.merge(baseline, on=["parameter", "budget_kw", "risk_target"], validate="many_to_one")
    data["wait_ratio"] = data.mean_wait_s / data.baseline_wait_s
    data["slowdown_ratio"] = data.mean_slowdown / data.baseline_slowdown
    data["risk_excess_pp"] = 100.0 * (data.risk_grid20s - data.risk_target)
    data["risk_feasible"] = data.risk_grid20s <= data.risk_target
    data.to_csv(OUT / "sensitivity_normalized.csv", index=False)

    summary = (
        data.groupby(["parameter", "level"], sort=False)
        .agg(
            scenarios=("budget_kw", "size"),
            mean_wait_ratio=("wait_ratio", "mean"),
            median_wait_ratio=("wait_ratio", "median"),
            worst_wait_ratio=("wait_ratio", "max"),
            mean_slowdown_ratio=("slowdown_ratio", "mean"),
            mean_risk_excess_pp=("risk_excess_pp", "mean"),
            worst_risk_excess_pp=("risk_excess_pp", "max"),
            feasible_scenarios=("risk_feasible", "sum"),
            mean_simulation_seconds=("simulation_seconds", "mean"),
            mean_solver_expansions=("solver_expansions", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(OUT / "sensitivity_summary.csv", index=False)
    with pd.ExcelWriter(OUT / "sensitivity_results.xlsx", engine="openpyxl") as writer:
        raw.to_excel(writer, sheet_name="full_metrics", index=False)
        data.to_excel(writer, sheet_name="normalized_metrics", index=False)
        summary.to_excel(writer, sheet_name="summary", index=False)
    return summary


def plot_results(data: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.linewidth": 1.1,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8,
            "savefig.dpi": 300,
        }
    )
    colors = {
        "feedback_gain_factor": "#C62828",
        "candidate_window": "#287A72",
        "search_expansions": "#426A9A",
    }
    labels = {
        "feedback_gain_factor": "Feedback gain multiplier",
        "candidate_window": "Candidate window M",
        "search_expansions": "Search expansion limit",
    }
    metrics = [
        ("wait_ratio", "Mean waiting time / nominal", 1.0),
        ("slowdown_ratio", "Mean bounded slowdown / nominal", 1.0),
        ("risk_excess_pp", "Exceedance above target (percentage points)", 0.0),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.25))
    wait_data = data
    parameter_xlabels = {
        "feedback_gain_factor": "Feedback gain multiplier",
        "candidate_window": "Candidate window M",
        "search_expansions": "Search expansion limit",
    }
    for ax, parameter in zip(axes, PARAMETER_LEVELS):
        subset = wait_data[wait_data.parameter == parameter]
        grouped = subset.groupby("level").wait_ratio
        means, low, high = grouped.mean(), grouped.min(), grouped.max()
        x = np.asarray(means.index, dtype=float)
        ax.plot(x, means.to_numpy(), marker="o", markersize=4, linewidth=1.6,
                color=colors[parameter])
        ax.fill_between(x, low.to_numpy(), high.to_numpy(), color=colors[parameter], alpha=0.14)
        ax.axhline(1.0, color="#555555", linewidth=0.9, linestyle="--")
        set_parameter_ticks(ax, parameter)
        ax.set_xlabel(parameter_xlabels[parameter])
        ax.set_ylabel("Mean waiting time / nominal")
        ax.grid(axis="y", color="#D9DDE1", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.6)
    fig.savefig(FIGURES / "01_overall_sensitivity.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(9.8, 8.0))
    for row, parameter in enumerate(PARAMETER_LEVELS):
        for col, budget in enumerate(BUDGETS):
            ax = axes[row, col]
            subset = data[(data.parameter == parameter) & (data.budget_kw == budget)]
            for target, marker in zip(TARGETS, ("o", "s", "^")):
                curve = subset[subset.risk_target == target].sort_values("level")
                y = 100.0 * (curve.wait_ratio.to_numpy() - 1.0)
                ax.plot(
                    curve.level,
                    y,
                    marker=marker,
                    markersize=3.5,
                    linewidth=1.3,
                    label=f"{target:.0%} target",
                )
            ax.axhline(0, color="#555555", linewidth=0.8, linestyle="--")
            ax.set_title(f"{labels[parameter]}, {budget} kW", fontsize=9)
            set_parameter_ticks(ax, parameter)
            if row == 2:
                ax.set_xlabel("Gain multiplier" if parameter == "feedback_gain_factor" else "Parameter value")
            if col == 0:
                ax.set_ylabel("Waiting-time change (%)")
            ax.grid(axis="y", color="#D9DDE1", linewidth=0.55)
            ax.spines[["top", "right"]].set_visible(False)
            if row == 0 and col == 0:
                ax.legend(frameon=False, loc="best")
    fig.tight_layout(pad=0.7)
    fig.savefig(FIGURES / "02_waiting_sensitivity_by_budget.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.25))
    for ax, parameter in zip(axes, PARAMETER_LEVELS):
        subset = data[data.parameter == parameter]
        grouped = subset.groupby("level").risk_excess_pp
        means, low, high = grouped.mean(), grouped.min(), grouped.max()
        x = np.asarray(means.index, dtype=float)
        ax.plot(x, means.to_numpy(), color=colors[parameter], marker="o",
                linewidth=1.5, markersize=3.5)
        ax.fill_between(x, low.to_numpy(), high.to_numpy(), color=colors[parameter], alpha=0.14)
        ax.axhline(0.0, color="#555555", linestyle="--", linewidth=0.9)
        set_parameter_ticks(ax, parameter)
        ax.set_xlabel(parameter_xlabels[parameter])
        ax.set_ylabel("Exceedance above target (pp)")
        ax.grid(axis="y", color="#D9DDE1", linewidth=0.55)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.6)
    fig.savefig(FIGURES / "03_risk_sensitivity.png", bbox_inches="tight")
    plt.close(fig)

    cost = (
        data[data.parameter == "search_expansions"]
        .groupby("level", as_index=False)
        .agg(
            replay_seconds=("simulation_seconds", "mean"),
            solver_expansions=("solver_expansions", "mean"),
        )
        .sort_values("level")
    )
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    ax.plot(cost.level, cost.replay_seconds, marker="o", color="#426A9A",
            linewidth=1.6, label="Replay time")
    set_parameter_ticks(ax, "search_expansions")
    ax.set_xlabel("Search expansion limit")
    ax.set_ylabel("Mean replay time (s)")
    ax.grid(axis="y", color="#D9DDE1", linewidth=0.55)
    ax.spines[["top", "right"]].set_visible(False)
    ax2 = ax.twinx()
    ax2.plot(cost.level, cost.solver_expansions / 1e6, marker="s", color="#C62828",
             linewidth=1.4, label="Solver expansions")
    ax2.set_ylabel("Mean cumulative expansions (million)")
    ax2.spines["top"].set_visible(False)
    lines, legend_labels = ax.get_legend_handles_labels()
    lines2, legend_labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, legend_labels + legend_labels2, frameon=False, loc="best")
    fig.tight_layout(pad=0.6)
    fig.savefig(FIGURES / "04_search_computation_cost.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    started = time.time()
    raw = run_grid()
    summary = summarize(raw)
    normalized = pd.read_csv(OUT / "sensitivity_normalized.csv")
    plot_results(normalized)
    manifest = {
        "full_replay_jobs_per_case": 165652,
        "scenarios": len(raw),
        "budgets_kw": BUDGETS,
        "risk_targets": TARGETS,
        "eta_base_by_budget": BASE_GAIN,
        "eta_multipliers": ETA_FACTORS,
        "candidate_windows": WINDOWS,
        "search_expansion_limits": EXPANSIONS,
        "figures": [
            "01_overall_sensitivity.png",
            "02_waiting_sensitivity_by_budget.png",
            "03_risk_sensitivity.png",
            "04_search_computation_cost.png",
        ],
        "elapsed_seconds": time.time() - started,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Sensitivity experiment completed.")
    print(summary.to_string(index=False))
    print(f"Outputs: {OUT}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plots-only", action="store_true")
    args = parser.parse_args()
    if args.plots_only:
        normalized = pd.read_csv(OUT / "sensitivity_normalized.csv")
        plot_results(normalized)
    else:
        main()
