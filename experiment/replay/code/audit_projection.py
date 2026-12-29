"""Audit the frozen OCR-BF controller on all nine full PM100 replays."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numba import njit
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from run_batch import DEST, EPOCH, ROOT, TEST, invoke, load
from batch_simulator import PRICE_MAX, PRICE_MIN
from independent_power import grid_power

BUDGETS = (350, 500, 650)
TARGETS = (.01, .02, .05)
METRICS = ("upper_correction", "lower_correction", "upper_clips", "lower_clips",
           "upper_hits", "lower_hits", "exceedances")


@njit(cache=True)
def controller(over, target, gain, initial, lower, upper):
    price = np.empty(len(over) + 1)
    price[0] = initial
    terms = np.empty((len(over), 7))
    for k in range(len(over)):
        raw = price[k] + gain * (int(over[k]) - target) * 20. / 20.
        price[k + 1] = min(upper, max(lower, raw))
        up, down = max(raw - upper, 0.), max(lower - raw, 0.)
        terms[k] = (up, down, 1. if up > 0. else 0., 1. if down > 0. else 0.,
                    1. if price[k + 1] == upper else 0.,
                    1. if price[k + 1] == lower else 0., 1. if over[k] else 0.)
    return price, terms


def self_check():
    price, terms = controller(np.array([True, True, True, False, False, False]),
                              .5, 2., 0., -1., 1.)
    np.testing.assert_array_equal(price, [0, 1, 1, 1, 0, -1, -1])
    np.testing.assert_array_equal(terms.sum(axis=0), [2, 1, 2, 1, 3, 2, 3])


def prefix_indices(n):
    return np.unique(np.r_[1, n, np.arange(500, n, 500),
                            [2**i for i in range(n.bit_length())]])


def path_rows(key, phase, first, end, price, cumulative, tick_s, gain):
    """Use local K for this interval; do not reset the controller state."""
    checkpoints = prefix_indices(end - first)
    endpoints = first + checkpoints
    values = cumulative[endpoints] - cumulative[first]
    frame = pd.DataFrame(dict(zip(METRICS, values.T)))
    for name in METRICS[2:]:
        frame[name] = frame[name].astype(np.int64)
    frame = frame.assign(**key, phase=phase, K=checkpoints,
                         utc=EPOCH + pd.to_timedelta(tick_s[endpoints - 1], unit="s"),
                         lambda_start=price[first], lambda_post=price[endpoints])
    frame["utc"] = frame["utc"].dt.strftime("%Y-%m-%d %H:%M:%S")
    for name in METRICS[2:6]:
        frame[name + "_rate"] = frame[name] / checkpoints
    frame["R_K"] = frame.exceedances / checkpoints
    frame["S_plus_per_K"] = frame.upper_correction / checkpoints
    frame["S_minus_per_K"] = frame.lower_correction / checkpoints
    frame["bound_gap"] = (PRICE_MAX - PRICE_MIN + frame.upper_correction) / (gain * checkpoints)
    frame["risk_upper_bound"] = key["alpha"] + frame.bound_gap
    frame["identity_residual_W"] = (
        gain * (frame.exceedances - key["alpha"] * checkpoints)
        - (frame.lambda_post - price[first] - frame.lower_correction + frame.upper_correction))
    columns = ["budget_kw", "alpha", "eta", "phase", "K", "utc"]
    return frame[columns + [c for c in frame if c not in columns]]


def run_cell(jobs, arrays, budget, alpha, gain):
    t0 = perf_counter()
    result, _ = invoke("OCR-BF", jobs, arrays, budget, alpha, 0, 256)
    starts, _, stats, _, _, account = result[:6]
    tag = f"OCR-BF_B{budget}_a{alpha:.2f}_phase"
    original = pd.read_parquet(DEST / "results/full/schedules" / (tag + ".parquet"),
                               columns=["source_row", "start_s"])
    np.testing.assert_array_equal(original.source_row, jobs.source_row)
    np.testing.assert_array_equal(starts, original.start_s)
    total, occupancy = grid_power(starts, arrays[1], arrays[3], arrays[7],
                                  arrays[8], arrays[9], 0)
    occupied = occupancy > 0
    over = total[occupied] > budget * 1000.
    tick_s = np.flatnonzero(occupancy) * 20
    boundary = (TEST - EPOCH).total_seconds()
    last_arrival = float(jobs.arrival_s.max())
    cut1 = int(tick_s.searchsorted(boundary))
    cut2 = int(tick_s.searchsorted(last_arrival, side="right"))
    cuts = (0, cut1, cut2, len(over))
    price, terms = controller(over, alpha, gain, 50., PRICE_MIN, PRICE_MAX)
    cumulative = np.vstack((
        np.zeros((1, 7), dtype=np.float64),
        np.cumsum(terms, axis=0, dtype=np.float64),
    ))
    max_identity_error = float(np.max(np.abs(
        gain * (cumulative[:, -1] - alpha * np.arange(len(price)))
        - (price - price[0] - cumulative[:, 1] + cumulative[:, 0]))))
    assert max_identity_error < 1e-5, max_identity_error
    for region, (i, j) in enumerate(zip(cuts, cuts[1:])):
        assert j > i
        delta = cumulative[j] - cumulative[i]
        np.testing.assert_array_equal([j - i, delta[-1]], stats[region, 8:10])
        np.testing.assert_allclose(account[region, [0, 1, 3, 4, 5]],
                                   [price[i], price[j], delta[1], delta[0], j - i],
                                   atol=1e-6, rtol=0)
    phases = (("calibration", 0, cut1), ("test_arrivals", cut1, cut2),
              ("drain", cut2, len(over)), ("test_plus_drain", cut1, len(over)),
              ("full", 0, len(over)))
    key = {"budget_kw": budget, "alpha": alpha, "eta": gain}
    frames = [path_rows(key, phase, i, j, price, cumulative, tick_s, gain)
              for phase, i, j in phases]
    summary = pd.concat([frame.tail(1) for frame in frames], ignore_index=True)
    summary["risk_feasible"] = summary.R_K <= alpha
    summary["lambda_min_post"] = [float(price[i + 1:j + 1].min()) for _, i, j in phases]
    summary["lambda_max_post"] = [float(price[i + 1:j + 1].max()) for _, i, j in phases]
    summary["max_full_prefix_identity_error_W"] = max_identity_error
    summary["schedule_matches_frozen"] = True
    summary["replay_and_audit_s"] = perf_counter() - t0
    return summary, pd.concat(frames, ignore_index=True)


def plot_paths(prefix, out):
    sample = prefix[prefix.phase == "full"]
    colors = ("#176896", "#b84331", "#32604a")
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 12, "axes.linewidth": 1.5})
    for column, label in (("upper_correction", r"$S_K^+$ (W per effective node)"),
                          ("S_plus_per_K", r"$S_K^+/K$ (W per effective node)"),
                          ("upper_hits_rate", "Upper-bound hit frequency (%)"),
                          ("lower_hits_rate", "Lower-bound hit frequency (%)")):
        scale = 100 if column.endswith("_rate") else 1
        maximum = sample[column].max() * scale
        fig, axes = plt.subplots(1, 3, figsize=(12, 3), sharex=True, sharey=True,
                                layout="constrained")
        for ax, budget in zip(axes, BUDGETS):
            for alpha, color, style in zip(TARGETS, colors, ("-", "--", ":")):
                data = sample[(sample.budget_kw == budget) & (sample.alpha == alpha)]
                ax.plot(data.K / 1e5, data[column] * scale, color=color, ls=style, lw=1.6,
                        label=f"{alpha:.0%}")
            ax.set_title(f"{budget} kW")
            ax.set_xlabel(r"Active observations, $K$ ($10^5$)")
            ax.grid(axis="y", alpha=.2)
            ax.set_xlim(0, sample.K.max() / 1e5 * 1.04)
            if maximum == 0:
                ax.set_ylim(-.1, .35)
                ax.set_yticks([0])
            else:
                ax.set_ylim(-.035 * maximum, 1.32 * maximum)
        axes[-1].legend(title="Risk target", loc="upper right", frameon=False)
        axes[0].set_ylabel(label)
        fig.savefig(out / f"OCR-BF_{column}.png", dpi=300, bbox_inches="tight", pad_inches=.04)
        plt.close(fig)


def write_excel(out, summary, prefix, environment):
    definitions = {
        "scope": "OCR-BF (legacy code name OCR-BF); frozen primary phase replay only.",
        "data": "42,111 calibration jobs and 123,541 test jobs; all 165,652 jobs replayed to completion.",
        "K": "Number of active 20-second post-dispatch observations in the selected prefix. Idle readings do not update the controller.",
        "phase": "full: all observations; calibration: before test cutoff; test_arrivals: cutoff through last arrival; drain: after last arrival; test_plus_drain: test_arrivals and drain.",
        "lambda": "State carried across phases; lambda_start is pre-update at the interval start, lambda_post is after observation K.",
        "hits": "Projected state equals the boundary after the update (exact equality, including arrival without positive clipping). Frequencies divide by K.",
        "clips": "Raw state strictly beyond the boundary, i.e., a positive projection correction. Frequencies divide by K.",
        "correction": "Sums of upper and lower projection corrections (W per effective node).",
        "S_plus_per_K": "Finite-run diagnostic for the o(K) condition. A zero value on an observed path does not prove the infinite-horizon condition.",
        "bound_gap": "(3000 - (-400) + upper_correction)/(eta*K); risk_upper_bound = alpha + bound_gap (unclipped).",
        "identity_residual_W": "eta*(exceedances-alpha*K) minus (lambda_post-lambda_start-lower_correction+upper_correction).",
        "checkpoints": "Every 500 active observations, powers of two and interval endpoint; all observations used for metrics and validation.",
        "reference_check": "Exact job starts against the frozen replay; exact active/exceedance counts and numerical agreement in price endpoints and corrections by region.",
    }
    sheets = {"Readme": pd.DataFrame(list(definitions.items()), columns=["field", "definition"]),
              "Test_9_configs": summary[summary.phase == "test_plus_drain"],
              "Full_9_configs": summary[summary.phase == "full"],
              "All_phases": summary, "Prefix_paths": prefix,
              "Run_metadata": pd.DataFrame(list(environment.items()), columns=["field", "value"])}
    with pd.ExcelWriter(out / "OCR-BF_projection_audit.xlsx", engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            sheet.freeze_panes = "G2" if name not in ("Readme", "Run_metadata") else "B2"
            sheet.auto_filter.ref = sheet.dimensions
            for j, cell in enumerate(sheet[1], 1):
                cell.fill = PatternFill("solid", fgColor="17445C")
                cell.font = Font(color="FFFFFF", bold=True)
                column = get_column_letter(j)
                sheet.column_dimensions[column].width = min(36, max(14, len(cell.value) + 2))
                if cell.value.endswith("_rate") or cell.value in (
                        "alpha", "R_K", "bound_gap", "risk_upper_bound"):
                    for row in range(2, sheet.max_row + 1):
                        sheet.cell(row, j).number_format = "0.000000%"
            if name in ("Readme", "Run_metadata"):
                sheet.column_dimensions["B"].width = 110
                for row in range(2, sheet.max_row + 1):
                    sheet.cell(row, 2).alignment = Alignment(wrap_text=True, vertical="top")
                    sheet.row_dimensions[row].height = 32


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    self_check()
    config = ROOT / "calibration/results_final/frozen_config.json"
    gains = json.loads(config.read_text(encoding="utf-8"))["selected_gain"]["1"]
    assert gains == {"350": 2., "500": 2., "650": .5}
    jobs, arrays = load()
    assert jobs.role.value_counts().to_dict() == {"test": 123541, "calibration": 42111}
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    summary, prefixes = [], []
    for budget in BUDGETS:
        for alpha in TARGETS:
            result, path = run_cell(jobs, arrays, budget, alpha, gains[str(budget)])
            summary.append(result)
            prefixes.append(path)
            test = result.iloc[3]
            print(f"{budget} kW {alpha:.0%}: K={test.K:,}, risk={test.R_K:.6%}, "
                  f"upper hits={test.upper_hits:,}, lower hits={test.lower_hits:,}, "
                  f"S+={test.upper_correction:.6g}, {test.replay_and_audit_s:.2f}s", flush=True)
    summary, prefixes = pd.concat(summary, ignore_index=True), pd.concat(prefixes, ignore_index=True)
    environment = {"python": sys.executable,
                   "execution": "Numba CPU: event replay, grid reconstruction, sequential update, and all-prefix cumulative metrics.",
                   "audit_code": str(Path(__file__).resolve()),
                   "frozen_simulator_sha256": hashlib.sha256(
                       (DEST / "code" / "batch_simulator.py").read_bytes()).hexdigest(),
                   "replay_start_utc": str(EPOCH), "test_cutoff_utc": str(TEST),
                   "last_arrival_utc": str(jobs.submit_time.max())}
    write_excel(out, summary, prefixes, environment)
    plot_paths(prefixes, out)
    print(f"Saved {len(summary)} summary rows and {len(prefixes)} prefix rows to {out}", flush=True)


if __name__ == "__main__":
    main()
