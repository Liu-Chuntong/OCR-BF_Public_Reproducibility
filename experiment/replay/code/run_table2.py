"""Reproduce all constrained Table 2 policies and the uncapped reference."""

import argparse
from pathlib import Path
import subprocess
import sys

import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = HERE.parent / "results"
EXTERNAL_RESULTS = ROOT / "artifacts"


def run(script, *arguments):
    command = [sys.executable, str(HERE / script), *map(str, arguments)]
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    run("run_primary_grid.py")
    run("d10_new_baselines.py")
    run("run_external_baselines.py", "--uncapped-only", "--workers", args.workers)

    core = pd.read_csv(RESULTS / "full_metrics.csv")
    core = core[core.role.eq("test")].copy()
    core["mean_wait_h"] = core.mean_wait_s / 3600
    core["R_K_percent"] = core.risk_grid20s * 100
    core = core[[
        "method", "budget_kw", "alpha", "mean_wait_h", "mean_slowdown", "R_K_percent"
    ]].rename(columns={"mean_slowdown": "mean_bounded_slowdown"})

    external = pd.read_csv(EXTERNAL_RESULTS / "external_baseline_results" / "D10_new_baselines.csv")
    external = external[external.method.isin(["KS-Stretch", "EASY-Fixed"])].copy()
    external["R_K_percent"] = external.risk * 100
    external = external[[
        "method", "budget_kw", "alpha", "mean_wait_h",
        "mean_bounded_slowdown", "R_K_percent"
    ]]
    combined = pd.concat([core, external], ignore_index=True)
    if len(combined) != 63:
        raise AssertionError(f"Expected 7 constrained policies x 9 settings, got {len(combined)} rows")
    combined = combined.sort_values(["budget_kw", "alpha", "method"]).reset_index(drop=True)
    combined.to_csv(RESULTS / "table2_all_constrained_policies.csv", index=False)

    uncapped_path = (
        EXTERNAL_RESULTS / "default_baselines" / "uncapped_reference.csv"
    )
    uncapped = pd.read_csv(uncapped_path)
    uncapped.to_csv(RESULTS / "table2_uncapped_reference.csv", index=False)
    print(f"Wrote {len(combined)} constrained results and the uncapped reference.")


if __name__ == "__main__":
    main()
