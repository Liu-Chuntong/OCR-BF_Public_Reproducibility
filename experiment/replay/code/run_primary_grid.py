"""Run the five closed-loop policies on all nine Table 2 configurations."""

import argparse
from pathlib import Path

import pandas as pd

import run_batch


RESULTS = Path(__file__).resolve().parents[1] / "results"
METHODS = ("OCR-BF", "DPB-BF", "MIR-BF", "GLOBAL-RC20", "SCAR-RC20")
BUDGETS = (350, 500, 650)
TARGETS = (0.01, 0.02, 0.05)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--budgets", nargs="+", choices=(350, 500, 650), type=int,
                        default=list(BUDGETS))
    parser.add_argument("--targets", nargs="+", choices=TARGETS, type=float,
                        default=list(TARGETS))
    args = parser.parse_args()
    run_batch.RESULTS = RESULTS
    for budget in args.budgets:
        for target in args.targets:
            for method in args.methods:
                run_batch.run_one(method, budget, target, "full", replay=0,
                                  search_budget=256)

    parts = []
    for budget in args.budgets:
        for target in args.targets:
            for method in args.methods:
                path = RESULTS / "full" / f"{method}_B{budget}_a{target:.2f}_phase_metrics.csv"
                parts.append(pd.read_csv(path))
    table = pd.concat(parts, ignore_index=True)
    table.to_csv(RESULTS / "full_metrics.csv", index=False)
    print(f"Wrote {len(table)} metric rows to {RESULTS / 'full_metrics.csv'}")


if __name__ == "__main__":
    main()
