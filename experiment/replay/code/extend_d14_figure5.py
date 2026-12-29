"""Run KS-Stretch and EASY-Fixed in D14's dual-pool setting and redraw Figure 5."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

import run_batch as rb
import run_d14 as d14
from d14_kernel import replay
from paper_config import EASY_MARGINS, KS_MULTIPLIERS


ROOT = Path(__file__).resolve().parents[3]
OUT = d14.OUT
FIGURES = OUT / "figures"
METHOD_NAMES = d14.METHODS + ["KS-Stretch", "EASY-Fixed"]
COLORS = ["#a42e34", "#415c71", "#575757", "#2f7864", "#745589",
          "#222222", "#2e8b57"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]
TIERS = {386: 350, 475: 500, 564: 650}


def run_new_baselines():
    design = json.loads((OUT / "A_design.json").read_text(encoding="utf-8"))
    jobs, arrays = rb.load()
    duration = jobs.pred_runtime_s.to_numpy(float)
    test = jobs.role.eq("test").to_numpy()
    gpu = jobs.num_gpus_req.gt(0).to_numpy(np.int64)
    pools = gpu
    caps = np.array([design["nodes_cpu"], design["nodes_gpu"]], dtype=np.int64)
    scales = np.array([design["cpu_multiplier"], design["gpu_multiplier"]], dtype=float)
    scaled = list(arrays)
    scaled[4] = arrays[4] * scales[pools]
    scaled[5] = arrays[5] * scales[pools]
    rows = []
    for budget_kw in design["budgets_kw"]:
        tier = TIERS[int(budget_kw)]
        for alpha in d14.TARGETS:
            params = [
                ("KS-Stretch", 5, KS_MULTIPLIERS[(tier, alpha)]),
                ("EASY-Fixed", 6, EASY_MARGINS[(tier, alpha)]),
            ]
            for name, method, parameter in params:
                print(f"START {name}: budget={budget_kw} kW target={alpha:.0%} p={parameter:g}",
                      flush=True)
                starts, counts, _ = replay(
                    *scaled, duration, pools, caps, scales, method, budget_kw * 1000.,
                    alpha, parameter, d14.prior(), 20, 0,
                    d14.loss_mask(arrays[0], 20, 0., 0, "Clean"), d14.CUT,
                )
                metrics = d14.evaluate(
                    arrays, starts, test, gpu, pools, scales, caps,
                    budget_kw * 1000., alpha, 20, counts,
                )
                rows.append(dict(method=name, budget_kw=budget_kw, alpha=alpha, **metrics))
                print(name, budget_kw, alpha, "risk", metrics["risk"],
                      "wait_h", metrics["wait_h"], "CPU P95", metrics["p95_h_cpu"],
                      "GPU P95", metrics["p95_h_gpu"], flush=True)
    result = pd.DataFrame(rows)
    assert len(result) == 18
    result.to_csv(OUT / "A_new_baselines.csv", index=False)
    return result


def load_all(new):
    old = pd.read_csv(OUT / "D14_A_all.csv")
    old = old[old.method.isin(d14.METHODS)].copy()
    data = pd.concat([old, new], ignore_index=True)
    assert len(data) == 63
    assert data.groupby(["budget_kw", "alpha"]).method.nunique().eq(7).all()
    data["feasible"] = data.risk <= data.alpha
    return data


def draw(data):
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman"], "font.size": 9,
        "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": .7,
        "axes.axisbelow": True, "grid.color": "#d4d4d4", "grid.linewidth": .52,
        "pdf.fonttype": 42, "legend.frameon": False, "legend.fontsize": 8.0,
    })
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.65), sharex=True)
    fig.subplots_adjust(left=.116, right=.985, bottom=.144, top=.835, wspace=.28, hspace=.31)
    cases = [(budget, alpha) for budget in sorted(data.budget_kw.unique())
             for alpha in d14.TARGETS]
    x = np.array([0, 1, 2, 3.6, 4.6, 5.6, 7.2, 8.2, 9.2])
    metrics = (
        ("risk", "Risk / target"),
        ("wait_h", "Mean wait (h)"),
        ("p95_h_cpu", "CPU P95 wait (h)"),
        ("p95_h_gpu", "GPU P95 wait (h)"),
    )
    for ax, (metric, ylabel), panel in zip(axes.flat, metrics, "abcd"):
        for method_index, method in enumerate(METHOD_NAMES):
            sub = (data[data.method == method]
                   .set_index(["budget_kw", "alpha"]).loc[cases])
            values = sub[metric].to_numpy(float)
            if metric == "risk":
                values = values / np.array([alpha for _, alpha in cases])
            ok = sub.feasible.to_numpy(bool)
            offset = .095 * (method_index - 3)
            ax.scatter(x[ok] + offset, values[ok], marker=MARKERS[method_index],
                       s=20 if method_index == 0 else 16, c=COLORS[method_index],
                       linewidths=.65, zorder=3)
            ax.scatter(x[~ok] + offset, values[~ok], marker=MARKERS[method_index],
                       s=20 if method_index == 0 else 16, facecolors="none",
                       edgecolors=COLORS[method_index], linewidths=.8, zorder=3)
        if metric == "risk":
            ax.axhline(1., color="#555555", linestyle="--", linewidth=.7)
            ax.set_ylim(.45, 1.5)
        else:
            ax.set_yscale("log")
        for boundary in (2.8, 6.4):
            ax.axvline(boundary, color="#b4b4b4", linewidth=.5)
        ax.set_xlim(-.62, 9.82)
        ax.set_xticks(x, ["1", "2", "5"] * 3)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y")
        ax.set_title(f"({panel})", loc="left", fontweight="bold", fontsize=9, pad=2)
    for ax in axes[-1, :]:
        for index, budget in zip((1, 4, 7), sorted(data.budget_kw.unique())):
            ax.text(x[index], -.255, f"{budget:g} kW", transform=ax.get_xaxis_transform(),
                    ha="center")
    fig.supxlabel("Risk target (%) within each power budget", y=.019, fontsize=9)
    handles = [
        Line2D([], [], marker=MARKERS[i], ls="", color=COLORS[i], label=method, markersize=4.5)
        for i, method in enumerate(METHOD_NAMES)
    ]
    handles.append(Line2D([], [], marker="o", ls="", markerfacecolor="none",
                          markeredgecolor="#595959", label="Above target", markersize=4.5))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.51, .992),
               ncol=4, handletextpad=.22, columnspacing=1.0)
    FIGURES.mkdir(exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(FIGURES / f"D14_A_heterogeneous_7policies.{extension}", dpi=300)
    plt.close(fig)


def main():
    new = run_new_baselines()
    data = load_all(new)
    draw(data)
    print("Saved seven-policy Figure 5 in", FIGURES)


if __name__ == "__main__":
    main()
