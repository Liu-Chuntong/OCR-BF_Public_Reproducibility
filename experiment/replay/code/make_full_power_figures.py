"""Reconstruct full event-time power and plot all nine primary scenarios.

The peak comparison supports regime-dependent peak reductions. The trajectory
grid uses hourly maxima of every recorded evaluation event, preserving each
case's exact peak without averaging away short excursions. Both figures use
the full test and queue-drain interval and all five primary policies.
"""

import hashlib
import json
import shutil
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.text import Text
import numpy as np
import pandas as pd
from numba import njit
from PIL import Image, ImageOps


DEST = Path(__file__).resolve().parents[1]
ROOT = DEST.parent
PAPER = DEST.parents[1] / "paper-output"
RESULTS = DEST / "results"
SOURCE = RESULTS / "figure_source"
CACHE = SOURCE / "full_power_events"
FIGURES = DEST / "figures"
METHODS = ["OCR-BF", "DPB-BF", "MIR-BF", "GLOBAL-RC20", "SCAR-RC20"]
MAIN = METHODS[0]
SCENARIOS = [(b, a) for b in (350, 500, 650) for a in (.01, .02, .05)]
COLORS = dict(zip(METHODS, ["#C62828", "#B09238", "#527CAC", "#39877A", "#927AAA"]))
FONT = "Times New Roman"
WIDTH = 7.16
TEST_S = 31 * 86400.
EPOCH = pd.Timestamp("2020-07-01", tz="UTC")
MANIFEST = []

plt.rcParams.update({
    "font.family": "serif", "font.serif": [FONT], "font.size": 9,
    "axes.labelsize": 10, "axes.titlesize": 10, "legend.fontsize": 8.5,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.linewidth": 1.5,
    "axes.unicode_minus": False, "path.simplify": False,
    "mathtext.fontset": "custom", "mathtext.rm": FONT,
    "mathtext.it": FONT + ":italic", "mathtext.bf": FONT + ":bold",
    "savefig.dpi": 300,
})


@njit(cache=True)
def sum_at_events(events, starts, runtime, nodes, offsets, lengths, power):
    """Sum the causal replay plant at its post-dispatch evaluation events."""
    aggregate = np.zeros(len(events), np.float64)
    occupancy = np.zeros(len(events), np.int32)
    for j in range(len(starts)):
        begin = np.searchsorted(events, starts[j])
        end = np.searchsorted(events, starts[j] + runtime[j])
        for k in range(begin, end):
            elapsed = events[k] - starts[j]
            position = int(elapsed / runtime[j] * lengths[j])
            position = min(max(position, 0), lengths[j] - 1)
            aggregate[k] += power[offsets[j] + position]
            occupancy[k] += nodes[j]
    return aggregate, occupancy


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def reconstruct():
    CACHE.mkdir(parents=True, exist_ok=True)
    jobs = pd.read_parquet(ROOT / "data" / "predictions.parquet")
    jobs = jobs[jobs.submit_time >= EPOCH].reset_index(drop=True)
    assert len(jobs) == 165652 and (jobs.role == "test").sum() == 123541
    arrival = (jobs.submit_time - EPOCH).dt.total_seconds().to_numpy(float)
    runtime = jobs.run_time.to_numpy(float)
    nodes = jobs.num_nodes_req.to_numpy(np.int64)
    offsets = jobs.power_offset.to_numpy(np.int64)
    lengths = jobs.power_length.to_numpy(np.int64)
    power = np.memmap(ROOT / "data" / "power.f32", mode="r", dtype=np.float32)
    metrics = pd.read_csv(RESULTS / "full_metrics.csv")
    metrics = metrics[(metrics.role == "test") & metrics.method.isin(METHODS)]
    assert len(metrics) == 45
    audit_rows, hourly, provenance = [], [], []
    last_arrival = float(arrival.max())
    for budget, alpha in SCENARIOS:
        for method in METHODS:
            tag = f"{method}_B{budget}_a{alpha:.2f}_phase"
            schedule_path = RESULTS / "full" / "schedules" / (tag + ".parquet")
            stored_audit = json.loads(
                (RESULTS / "full" / (tag + "_audit.json")).read_text(encoding="utf-8"))
            schedule = pd.read_parquet(schedule_path)
            assert np.array_equal(schedule.source_row.to_numpy(), jobs.source_row.to_numpy())
            starts = schedule.start_s.to_numpy(float)
            finishes = starts + runtime
            assert np.all(starts >= arrival)
            cache = CACHE / (tag + ".parquet")
            hash_path = CACHE / (tag + ".sha256")
            schedule_hash = digest(schedule_path)
            if (cache.exists() and hash_path.exists()
                    and hash_path.read_text(encoding="ascii").strip() == schedule_hash):
                data = pd.read_parquet(cache)
            else:
                # Arrivals, completions, starts, and ticks exhaust the replay's
                # evaluation clock; no unobserved intra-event extrema are added.
                ticks = np.arange(int(finishes.max() / 20) + 2) * 20.
                events = np.unique(np.concatenate([arrival, starts, finishes, ticks]))
                aggregate, occupancy = sum_at_events(
                    events, starts, runtime, nodes, offsets, lengths, power)
                data = pd.DataFrame({
                    "time_s": events, "power_w": aggregate, "nodes": occupancy,
                    "is_monitor": np.remainder(events, 20) == 0,
                })
                data.to_parquet(cache, index=False, compression="zstd")
                hash_path.write_text(schedule_hash + "\n", encoding="ascii")
            row = metrics[
                (metrics.method == method) & (metrics.budget_kw == budget)
                & np.isclose(metrics.alpha, alpha)].iloc[0]
            monitor = data[data.is_monitor]
            assert abs(monitor.power_w.max() - stored_audit["independent_peak_w"]) < 1e-5
            assert data.nodes.max() <= 980
            test = data[data.time_s >= TEST_S].copy()
            active_meter = test[test.is_monitor & (test.nodes > 0)]
            actual_risk = float((active_meter.power_w > budget * 1000).mean())
            peak_w = float(test.power_w.max())
            assert abs(peak_w / 1000 - row.peak_power_kw) < 1e-8, (tag, peak_w, row.peak_power_kw)
            assert abs(actual_risk - row.risk_grid20s) < 1e-12, (tag, actual_risk, row.risk_grid20s)
            test["hour"] = np.floor((test.time_s - TEST_S) / 3600).astype(int)
            peak_ids = test.groupby("hour", sort=True).power_w.idxmax()
            per_hour = test.loc[peak_ids, ["hour", "time_s", "power_w"]].copy()
            per_hour["method"], per_hour["budget_kw"], per_hour["alpha"] = method, budget, alpha
            per_hour["day_since_test"] = (per_hour.hour + .5) / 24
            per_hour["event_day_since_test"] = (per_hour.time_s - TEST_S) / 86400
            per_hour["power_kw"] = per_hour.power_w / 1000
            assert abs(per_hour.power_kw.max() - row.peak_power_kw) < 1e-8
            hourly.append(per_hour)
            peak_index = test.power_w.idxmax()
            audit_rows.append({
                "method": method, "budget_kw": budget, "alpha": alpha,
                "jobs_per_replay": len(jobs), "test_jobs": int((jobs.role == "test").sum()),
                "evaluation_events_test": len(test),
                "active_monitor_readings_test": len(active_meter),
                "event_peak_kw": peak_w / 1000,
                "reported_peak_kw": float(row.peak_power_kw),
                "peak_error_kw": peak_w / 1000 - row.peak_power_kw,
                "monitor_grid_peak_kw": float(test.loc[test.is_monitor, "power_w"].max() / 1000),
                "hourly_max_peak_kw": float(per_hour.power_kw.max()),
                "risk_grid20s": actual_risk, "risk_target_met": bool(actual_risk <= alpha),
                "risk_error": actual_risk - row.risk_grid20s,
                "peak_day_since_test": float((test.loc[peak_index, "time_s"] - TEST_S) / 86400),
                "drain_day_since_test": float((finishes.max() - TEST_S) / 86400),
                "last_arrival_day_since_test": (last_arrival - TEST_S) / 86400,
                "schedule_sha256": schedule_hash,
            })
            provenance.append({"case": tag, "schedule_sha256": schedule_hash,
                               "event_file": str(cache.relative_to(DEST))})
            print("CHECK", tag, f"peak={peak_w / 1000:.2f}",
                  f"risk={100 * actual_risk:.4f}%", flush=True)
    audit = pd.DataFrame(audit_rows)
    hourly = pd.concat(hourly, ignore_index=True)
    audit.to_csv(SOURCE / "25_peak_all_configs.csv", index=False)
    hourly.to_csv(SOURCE / "26_power_all_configs_hourly_max.csv", index=False)
    return audit, hourly, provenance


def new_grid(height, left):
    fig, axes = plt.subplots(3, 3, figsize=(WIDTH, height), sharex=True)
    fig.subplots_adjust(left=left, right=.988, bottom=.095, top=.955,
                        wspace=.18, hspace=.37)
    for i, (ax, (budget, alpha)) in enumerate(zip(axes.flat, SCENARIOS)):
        ax.set_title(f"({chr(97 + i)}) {budget} kW, {int(alpha * 100)}% target",
                     loc="left", pad=6)
        ax.tick_params(direction="out", length=3, width=1)
        for spine in ax.spines.values():
            spine.set_linewidth(1.5)
        ax.set_axisbelow(True)
    return fig, axes


def export(fig, name, claim, source):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legends = []
    for ax in fig.axes:
        legend = ax.get_legend()
        if legend is not None:
            axes_box, key_box = ax.get_window_extent(renderer), legend.get_window_extent(renderer)
            inside = (key_box.x0 >= axes_box.x0 and key_box.x1 <= axes_box.x1
                      and key_box.y0 >= axes_box.y0 and key_box.y1 <= axes_box.y1)
            assert inside, (name, "legend outside axes")
            legends.append({"inside_axes": bool(inside),
                            "labels": [t.get_text() for t in legend.get_texts()]})
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    files = {font_manager.findfont(t.get_fontproperties()) for t in texts}
    assert all(font_manager.FontProperties(fname=p).get_name() == FONT for p in files)
    # Adjust the physical canvas before cropping, so type remains 8.5--10 pt
    # when the resulting PNG is placed at the full manuscript text width.
    for _ in range(10):
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=300, bbox_inches="tight", pad_inches=.02)
        buf.seek(0)
        image = Image.open(buf).convert("RGB")
        array = np.asarray(image)
        y, x = np.where(array.min(axis=2) < 255)
        image = ImageOps.expand(
            image.crop((int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1)),
            border=4, fill="white")
        error = round(WIDTH * 300) - image.width
        if abs(error) <= 1:
            break
        size = fig.get_size_inches()
        fig.set_size_inches(size[0] + error / 300, size[1], forward=True)
    path = FIGURES / (name + ".png")
    image.save(path, dpi=(300, 300))
    (PAPER / "figures").mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, PAPER / "figures" / path.name)
    array = np.asarray(image)
    y, x = np.where(array.min(axis=2) < 245)
    margins = [int(x.min()), int(image.width - 1 - x.max()),
               int(y.min()), int(image.height - 1 - y.max())]
    assert max(margins) <= 10
    assert abs(image.width / 300 - WIDTH) <= .01
    MANIFEST.append({
        "file": path.name, "claim": claim, "archetype": "quantitative grid",
        "panels": 9, "source": source, "font": FONT,
        "minimum_font_pt": min(t.get_fontsize() for t in texts),
        "maximum_font_pt": max(t.get_fontsize() for t in texts),
        "font_files": sorted(Path(p).name for p in files),
        "dpi": 300, "pixels": list(image.size), "blank_pixels_L_R_T_B": margins,
        "width_inches": image.width / 300, "spines_pt": 1.5,
        "legends": legends, "replicates": "One fixed full-workload replay per policy and scenario.",
    })
    plt.close(fig)
    print("FIGURE", path.name, image.size, flush=True)


def peak_figure(audit):
    fig, axes = new_grid(5.7, .145)
    for i, (ax, (budget, alpha)) in enumerate(zip(axes.flat, SCENARIOS)):
        case = audit[(audit.budget_kw == budget) & np.isclose(audit.alpha, alpha)].set_index("method")
        for k, method in enumerate(METHODS):
            row = case.loc[method]
            ax.barh(k, row.event_peak_kw, height=.55, color=COLORS[method],
                    alpha=1 if method == MAIN else .7, zorder=3)
            suffix = "" if row.risk_target_met else r"$\dagger$"
            ax.text(row.event_peak_kw + 14, k, f"{row.event_peak_kw:.2f}" + suffix,
                    va="center", ha="left", fontsize=9, color="#202020")
        ax.axvline(budget, color="#555555", ls="--", lw=1, zorder=2)
        ax.set(xlim=(0, 1120), ylim=(4.65, -.75))
        ax.set_yticks(range(5))
        ax.set_yticklabels(METHODS if i % 3 == 0 else [])
        ax.set_xticks([0, 400, 800])
        ax.grid(axis="x", color="#E7E7E7", linewidth=.5)
    fig.supxlabel("Peak aggregate job power (kW)", fontsize=10, y=.015)
    export(fig, "25_peak_all_configs",
           "Peak reductions vary by regime; all five policies and all nine cases are shown.",
           "figure_source/25_peak_all_configs.csv")


def power_figure(audit, hourly):
    fig, axes = new_grid(6.25, .072)
    end = float(audit.drain_day_since_test.max())
    last_arrival = float(audit.last_arrival_day_since_test.iloc[0])
    for i, (ax, (budget, alpha)) in enumerate(zip(axes.flat, SCENARIOS)):
        case = hourly[(hourly.budget_kw == budget) & np.isclose(hourly.alpha, alpha)]
        for method in METHODS[1:] + [MAIN]:
            data = case[case.method == method].sort_values("hour")
            ax.plot(data.day_since_test, data.power_kw, color=COLORS[method],
                    lw=1.5 if method == MAIN else 1,
                    alpha=1 if method == MAIN else .6,
                    zorder=5 if method == MAIN else 2, label=method)
        ax.axhline(budget, color="#444444", ls="--", lw=1.0, zorder=6)
        ax.axvline(last_arrival, color="#666666", ls=":", lw=1.0, zorder=6)
        ax.set(xlim=(0, end + 1), ylim=(0, 1060))
        ax.set_xticks([0, 50, 100])
        ax.set_yticks([0, 400, 800])
        if i % 3 != 0:
            ax.tick_params(labelleft=False)
        ax.grid(axis="y", color="#E7E7E7", linewidth=.5)
    handles = [Line2D([], [], color=COLORS[m], lw=1.5 if m == MAIN else 1,
                      alpha=1 if m == MAIN else .6, label=m) for m in METHODS]
    axes[0, 0].legend(handles=handles, loc="upper left", borderaxespad=.45,
                      handlelength=1.6, handletextpad=.4, labelspacing=.25,
                      facecolor="white", framealpha=.94, edgecolor="none")
    axes[0, 0].annotate(
        "Arrivals end", xy=(last_arrival, 760), xycoords="data",
        xytext=(.80, .86), textcoords="axes fraction", fontsize=9,
        ha="center", va="center", zorder=8,
        arrowprops={"arrowstyle": "->", "lw": .8, "color": "#555555"})
    axes[0, 0].annotate(
        "Budget", xy=(end * .82, 350), xycoords="data",
        xytext=(.81, .48), textcoords="axes fraction", fontsize=9,
        ha="center", va="center",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1, "alpha": .9},
        arrowprops={"arrowstyle": "->", "lw": .8, "color": "#555555"})
    fig.supxlabel("Test time (days since August 1)", fontsize=10, y=.015)
    fig.supylabel("Hourly peak aggregate job power (kW)", fontsize=10, x=.008)
    export(fig, "26_power_all_configs",
           "Complete test and queue-drain power profiles, with exact peaks retained in hourly maxima.",
           "figure_source/26_power_all_configs_hourly_max.csv")


def main():
    audit, hourly, provenance = reconstruct()
    peak_figure(audit)
    power_figure(audit, hourly)
    output = {
        "experiment_rerun": False,
        "procedure": "Independent reconstruction from all saved full-workload schedules and job-power traces.",
        "cases_checked": len(audit), "scenarios": 9, "policies": METHODS,
        "jobs_per_replay": 165652, "test_jobs_per_replay": 123541,
        "test_start_utc": "2020-08-01T00:00:00Z",
        "includes_complete_queue_drain": True,
        "maximum_peak_error_kw": float(audit.peak_error_kw.abs().max()),
        "maximum_risk_error": float(audit.risk_error.abs().max()),
        "maximum_hourly_peak_error_kw": float(
            (audit.hourly_max_peak_kw - audit.event_peak_kw).abs().max()),
        "peak_definition": "Maximum post-dispatch power at arrival, completion, or 20-second monitor events.",
        "trajectory_display": "Hourly maxima of all evaluation events; not hourly averages.",
        "calibration_interval": "Reconstructed for audit, excluded from displayed test metrics and trajectories.",
        "provenance": provenance, "figures": MANIFEST,
    }
    (SOURCE / "full_power_figures_audit.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8")
    print("DONE", len(audit), "policy/scenario cases; exact peak and risk agreement.", flush=True)


if __name__ == "__main__":
    main()
