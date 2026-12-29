"""Export D14 audit tables and publication-sized plots from saved simulations."""
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

from run_d14 import OUT, METHODS, TELEMETRY


COLORS = ["#a42e34", "#415c71", "#575757", "#2f7864", "#745589"]
SYMBOLS = ["o", "s", "^", "D", "v"]
SERVICE = {"wait_h": "Mean wait", "slow": "Mean bounded slowdown",
           "p95_h_cpu": "CPU P95 wait", "p95_h_gpu": "GPU P95 wait"}
SCENARIOS = list(dict.fromkeys(t[0] for t in TELEMETRY))
LABELS = ["Clean", "40 s", "60 s", "+20 s", "+60 s", "5%", "10%", "60 s gaps"]


def load_runs(stage):
    d = pd.concat([pd.read_csv(OUT/f"{stage}_{m}.csv") for m in METHODS], ignore_index=True)
    assert not d.isna().any().any()
    assert len(d) == (45 if stage == "A" else 80)
    np.testing.assert_array_equal(d.feasible, d.risk <= d.alpha)
    np.testing.assert_allclose(d.risk, d.exceedances/d.K, rtol=0., atol=1e-14)
    assert d.groupby(["scenario", "budget_kw", "alpha", "seed"]).method.nunique().eq(5).all()
    return d


def compare(frame, keys, metrics):
    rows = []
    for cell, data in frame.groupby(keys, sort=False):
        ours = data[data.method == METHODS[0]].iloc[0]
        feasible = data[data.feasible & (data.method != METHODS[0])]
        for metric in metrics:
            row = dict(zip(keys, cell), metric=metric, OCR_BF=ours[metric],
                       OCR_feasible=ours.feasible, OCR_risk=ours.risk, feasible_baselines=len(feasible))
            if feasible.empty:
                row.update(reference="", reference_value=np.nan, gain_pct=np.nan,
                           result="No feasible baseline" if ours.feasible else "Not feasible")
            else:
                ref = feasible.sort_values([metric, "method"]).iloc[0]
                imp = 100.*(1.-ours[metric]/ref[metric]) if ref[metric] else (0. if ours[metric] == 0 else np.nan)
                tie = np.isclose(ours[metric], ref[metric], atol=1e-10, rtol=1e-10)
                row.update(reference=ref.method, reference_value=ref[metric], gain_pct=imp,
                           result="Not feasible" if not ours.feasible else
                           ("Tie" if tie else ("Win" if ours[metric] < ref[metric] else "Loss")))
            rows.append(row)
    return pd.DataFrame(rows)


def compare_clean(data):
    ref = data[data.scenario == "Clean"].set_index("method")
    b = data.copy()
    b["risk_delta_pp"] = 100*(b.risk - b.method.map(ref.risk))
    for m in ("wait_h", "slow", "grid_duration_h"):
        b[m+"_change_pct"] = 100*(b[m]/b.method.map(ref[m])-1.)
    return b


def format_xlsx(tables, file):
    units = {"alpha", "risk", "OCR_risk", "loss_rate", "risk_min", "risk_max", "risk_mean"}
    with pd.ExcelWriter(file, engine="openpyxl") as writer:
        for name, df in tables.items():
            df.to_excel(writer, sheet_name=name, index=False)
            ws = writer.sheets[name]
            ws.freeze_panes = "B2"
            ws.auto_filter.ref = ws.dimensions
            ws.sheet_view.showGridLines = False
            ws.row_dimensions[1].height = 23
            for col, field in enumerate(df.columns, 1):
                header = ws.cell(1, col)
                header.font = Font(name="Times New Roman", bold=True)
                text = df[field].dtype == object
                width = max(len(field)+2, min(55, df[field].astype(str).str.len().max()+2)) if text else max(13,len(field)+2)
                ws.column_dimensions[get_column_letter(col)].width = min(width, 31) if field != "Definition" else 110
                for cell in list(ws.columns)[col-1][1:]:
                    cell.font = Font(name="Times New Roman", bold=cell.value == "OCR-BF" or cell.value == "Win")
                    if field in units:
                        cell.number_format = "0.0000%"
                    elif isinstance(cell.value, float):
                        cell.number_format = "#,##0.0000"
                    if field == "Definition":
                        ws.row_dimensions[cell.row].height = 33
                        cell.alignment = Alignment(wrap_text=True, vertical="center")


def style():
    plt.rcParams.update({
        "font.family": "Times New Roman", "font.size": 9,
        "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": .7,
        "axes.axisbelow": True, "grid.color": "#d4d4d4", "grid.linewidth": .52,
        "pdf.fonttype": 42, "legend.frameon": False, "legend.fontsize": 8.5,
    })


def legend(fig, paired=False):
    handles = [Line2D([], [], marker=mark, ls="", color=clr, label=method, markersize=4.8)
               for method, clr, mark in zip(METHODS, COLORS, SYMBOLS)]
    if paired:
        handles.append(Line2D([], [], marker="o", markerfacecolor="none", color="#595959",
                              ls="", label="Above target", markersize=4.8))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.51, .991), ncol=3 if paired else 5,
               handletextpad=.22, columnspacing=1.2)


def save_fig(fig, name):
    dest = OUT/"figures"
    dest.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(dest/f"{name}.{ext}", dpi=300)
    plt.close(fig)


def plot_a(data):
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.65), sharex=True)
    fig.subplots_adjust(left=.116, right=.985, bottom=.144, top=.849, wspace=.28, hspace=.31)
    cases = sorted(set(zip(data.budget_kw, data.alpha)))
    xx = np.array([0, 1, 2, 3.6, 4.6, 5.6, 7.2, 8.2, 9.2])
    budgets = sorted(data.budget_kw.unique())
    for ax, metric, ylabel, label in zip(axes.flat, ("risk", "wait_h", "p95_h_cpu", "p95_h_gpu"),
                                         ("Risk / target", "Mean wait (h)", "CPU P95 wait (h)", "GPU P95 wait (h)"),
                                         "abcd"):
        for i in [1,2,3,4,0]:
            sub = data[data.method == METHODS[i]].set_index(["budget_kw","alpha"]).loc[cases]
            vals = sub[metric].to_numpy()
            if metric == "risk":
                vals = vals/np.array([a for _,a in cases])
            for ok in (True, False):
                use = sub.feasible.to_numpy() == ok
                ax.scatter(xx[use]+.142*(i-2), vals[use],
                           facecolors=COLORS[i] if ok else "none", edgecolors=COLORS[i],
                           marker=SYMBOLS[i], s=21 if i == 0 else 17, linewidths=.72)
        if metric == "risk":
            ax.axhline(1, color="#555555", linestyle="--", linewidth=.7)
        else:
            ax.set_yscale("log")
        for x in (2.8, 6.4):
            ax.axvline(x, color="#b4b4b4", linewidth=.5)
        ax.set_xlim(-.59, 9.8)
        ax.set_xticks(xx, ["1", "2", "5"]*3)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y")
        ax.set_title(f"({label})", loc="left", fontweight="bold", fontsize=9, pad=2)
    for ax in axes[-1, :]:
        for i, b in zip((1,4,7), budgets):
            ax.text(xx[i], -.255, f"{b:g} kW", transform=ax.get_xaxis_transform(), ha="center")
    fig.supxlabel("Risk target (%) within each power budget", y=.019, fontsize=9)
    legend(fig, True)
    save_fig(fig, "D14_A_heterogeneous")


def plot_b(data):
    fig, axes = plt.subplots(2, 1, figsize=(7.1, 4.7), sharex=True)
    xx = np.array([0, 1.4, 2.4, 4., 5., 6.6, 7.6, 8.6])
    fig.subplots_adjust(left=.105, right=.986, top=.878, bottom=.183, hspace=.25)
    for ax, metric, ylabel, label in zip(axes, ("risk", "wait_h"),
                                         ("Reference-grid risk", "Mean wait (h)"), "ab"):
        for i in [1,2,3,4,0]:
            subset = data[data.method == METHODS[i]].groupby("scenario")[metric]
            mean, low, high = (f.reindex(SCENARIOS).to_numpy() for f in (subset.mean(), subset.min(), subset.max()))
            ax.errorbar(xx+.14*(i-2), mean, yerr=np.maximum(0., [mean-low, high-mean]), fmt=SYMBOLS[i],
                        ms=4.9 if i == 0 else 3.9, elinewidth=.7, capsize=1.7, color=COLORS[i])
        for a,b in [(0,1.4),(2.4,4),(5,6.6)]:
            ax.axvline((a+b)/2, color="#afafaf", linewidth=.55)
        ax.set_xlim(-.58, 9.14)
        ax.set_xticks(xx, LABELS)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y")
        ax.set_title(f"({label})", loc="left", fontweight="bold", fontsize=9, pad=2)
    axes[0].axhline(.02, color="#555555", linewidth=.8, linestyle="--")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=2))
    for x, name in [(0,"Reference"),(1.9,"Period"),(4.5,"Extra delay"),(7.6,"Missing readings")]:
        axes[-1].text(x, -.225, name, transform=axes[-1].get_xaxis_transform(), ha="center")
    fig.text(.5, .033, "Loss markers show means and min-max ranges over five paired seeds.", ha="center")
    legend(fig)
    save_fig(fig, "D14_B_telemetry")


def plot_gains(data):
    from matplotlib.colors import TwoSlopeNorm
    names = list(SERVICE)
    pivot = data.pivot(index="metric", columns=["budget_kw","alpha"], values="gain_pct").reindex(names)
    feas = data.pivot(index="metric", columns=["budget_kw","alpha"], values="OCR_feasible").reindex(names)
    val = pivot.to_numpy().copy()
    val[~feas.to_numpy()] = np.nan
    lim = max(15, np.nanmax(np.abs(val)))
    fig, ax = plt.subplots(figsize=(7.1, 2.55))
    fig.subplots_adjust(left=.244, right=.967, top=.95, bottom=.308)
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("#eeeeee")
    face = ax.imshow(val, cmap=cmap, norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim), aspect="auto")
    for i, name in enumerate(names):
        for j in range(len(pivot.columns)):
            x = val[i,j]
            text = f"{x:+.1f}" if np.isfinite(x) else "N/F"
            ax.text(j, i, text, fontsize=8.5, ha="center", va="center",
                    color="white" if np.isfinite(x) and abs(x) > .67*lim else "#222222")
    ax.set_xticks(range(len(pivot.columns)), [f"{b:g}\n{a:.0%}" for b,a in pivot.columns])
    ax.set_yticks(range(len(names)), [SERVICE[n] for n in names])
    ax.tick_params(length=0)
    bar = fig.colorbar(face, ax=ax, shrink=.94, pad=.025)
    bar.set_label("Reduction (%)")
    fig.text(.60, .050, "Budget (kW) and risk target; N/F = OCR-BF above target", ha="center", fontsize=8.5)
    save_fig(fig, "D14_A_risk_matched_gains")


def main():
    a, b = load_runs("A"), compare_clean(load_runs("B"))
    assert b.archived_starts_verified.sum() == 5
    assert b[b.scenario.str.startswith("Loss")].groupby(["scenario","method"]).seed.nunique().eq(5).all()
    ca = compare(a, ["budget_kw","alpha"], list(SERVICE)+["wait_h_cpu","wait_h_gpu","slow_cpu","slow_gpu"])
    cb = compare(b, ["scenario","seed"], ["wait_h","slow"])
    sa = ca.groupby(["metric","result"]).size().unstack(fill_value=0).reset_index()
    sb = b.groupby(["scenario","method"], sort=False).agg(
        runs=("risk","size"), feasible_runs=("feasible","sum"), risk_mean=("risk","mean"),
        risk_min=("risk","min"), risk_max=("risk","max"), wait_h_mean=("wait_h","mean"),
        wait_h_min=("wait_h","min"), wait_h_max=("wait_h","max"),
        wait_change_pct=("wait_h_change_pct","mean"), slowdown_mean=("slow","mean"),
        grid_duration_h=("grid_duration_h","mean"), mean_excess_kw=("mean_excess_kw","mean"),
        mean_read_age_s=("mean_read_age_s","mean")).reset_index()
    for name, table in [("A_all",a),("A_compare",ca),("A_wins",sa),("B_all",b),("B_compare",cb),("B_summary",sb)]:
        table.to_csv(OUT/f"D14_{name}.csv", index=False, encoding="utf-8-sig")
    design = json.loads((OUT/"A_design.json").read_text(encoding="utf-8"))
    notes = [
        ("Scope", "A is a trace-driven synthetic two-pool test, not a validation on a second real cluster."),
        ("Lisa access", "Zenodo 13685426 metadata inspected; SLURM archive retrieval timed out/returned HTTP 504. The 6.9 GB joined archive could not be range-read for targeted inspection."),
        ("Data", "Each run includes 42,111 calibration jobs and 123,541 test jobs, and drains the queue. Frozen PM100 predictions and workload order are shared."),
        ("A hardware", f"{design['nodes_cpu']} CPU-only and {design['nodes_gpu']} GPU nodes. CPU-class traces and predictions scaled by {design['cpu_multiplier']:.6f}; GPU-class traces unchanged. No migration or cross-pool placement."),
        ("SCAR context", "The low-power context label is recalculated from transformed job predictions using the original threshold; baseline gains stay frozen."),
        ("A budgets", f"The calibration-only uncapped reference P95 is {design['calibration_reference_q95_w']/1000:.3f} kW. Budgets are 65%, 80%, 95% of that reference rounded to the nearest kW."),
        ("B scope", "500 kW, 2% risk target. Period/delay/drop interventions apply to the replay including calibration. Shared masks per seed; no retuning."),
        ("B delay", "Additional delay beyond the original pipeline. Running-job anchors use past readings; post-dispatch feedback preserves the one-tick decision lag."),
        ("B loss", "Five paired seeds per random rate. Burst60 removes three successive samples every 30 minutes. Held readings do not trigger duplicate increments or feedback."),
        ("Comparison", "Risk/feasibility uses an independent full 20-second evaluation grid. Gains compare to the lowest value among risk-feasible baselines for that metric and cell. Negative values mean slower/higher."),
        ("Time", "Grid duration = exceedance count x 20 seconds. Mean and P95 waiting use submitted test jobs, whereas power metrics include all active jobs after the cutoff."),
        ("Validation", "All five clean schedules matched the original per-job starts exactly; occupancy audited at every start and release; new two-pool oracle checked against exhaustive enumeration."),
        ("Capacity", "CPU-only/GPU pool capacities use the historical completed calibration jobs and pretest max requests; class-specific power model preserves original runtime and trace shapes."),
    ]
    format_xlsx({"Readme":pd.DataFrame(notes,columns=["Topic","Definition"]),"A all runs":a,
                 "A risk matched":ca,"A win counts":sa,"B all runs":b,
                 "B risk matched":cb,"B summary":sb}, OUT/"OCR-BF_D14_results.xlsx")
    style()
    plot_a(a)
    plot_b(b)
    plot_gains(ca)
    print(sa.to_string(index=False))
    print(sb[sb.method == METHODS[0]].to_string(index=False))
    print("Excel, six CSV tables and three PNG/PDF figure pairs exported.", flush=True)


if __name__ == "__main__":
    main()
