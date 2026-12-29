"""Run the nine OCR-BF PM100 primary replays and verify Table 2 metrics."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_batch


PUBLIC_ROOT = Path(__file__).resolve().parents[3]
RESULTS = Path(__file__).resolve().parents[1] / "results"
REFERENCE = PUBLIC_ROOT / "reference" / "table2_ocrbf.csv"
INPUT_HASHES = {
    "jobs.parquet": "493bce28ec79db021345e6c5e21ef267ee6bb793f7cf79c8181c1df38c3f4092",
    "predictions.parquet": "c88649041ef632e03c945f27e18aa46719fe975f9b1886ca41550dd1d936e449",
    "power.f32": "a4d957e6a2af8c09020ba3251426147c0793f4f7756c78b30b7ca23122e589fe",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budgets", nargs="+", type=int, choices=(350, 500, 650))
    parser.add_argument("--targets", nargs="+", type=float, choices=(0.01, 0.02, 0.05))
    parser.add_argument("--output-dir", type=Path, default=RESULTS,
                        help="Use a new directory to run without resuming archived results.")
    args = parser.parse_args()
    input_dir = PUBLIC_ROOT / "experiment" / "data"
    input_hashes = {name: sha256(input_dir / name) for name in INPUT_HASHES}
    if input_hashes != INPUT_HASHES:
        raise ValueError(f"Frozen replay inputs differ from the verified PM100 files: {input_hashes}")
    budgets = args.budgets or [350, 500, 650]
    targets = args.targets or [0.01, 0.02, 0.05]
    results = args.output_dir.resolve()
    run_batch.RESULTS = results

    for budget in budgets:
        for target in targets:
            run_batch.run_one("OCR-BF", budget, target, "full", replay=0, search_budget=256)

    expected = pd.read_csv(REFERENCE)
    expected = expected[expected.budget_kw.isin(budgets) & expected.alpha.isin(targets)].copy()
    observed = []
    for budget in budgets:
        for target in targets:
            path = results / "full" / f"OCR-BF_B{budget}_a{target:.2f}_phase_metrics.csv"
            rows = pd.read_csv(path)
            test = rows.loc[rows.role.eq("test")].iloc[0]
            observed.append({
                "budget_kw": budget,
                "alpha": target,
                "mean_wait_h": test.mean_wait_s / 3600.0,
                "mean_bounded_slowdown": test.mean_slowdown,
                "R_K_percent": test.risk_grid20s * 100.0,
            })
    observed = pd.DataFrame(observed)
    expected = expected.merge(observed, on=["budget_kw", "alpha"],
                              suffixes=("_reference", "_run"), validate="one_to_one")
    if len(expected) != len(budgets) * len(targets):
        raise AssertionError("The replay and reference must cover all requested scenarios.")
    checks = {
        "mean_wait_h": np.allclose(expected.mean_wait_h_reference, expected.mean_wait_h_run,
                                   rtol=1e-10, atol=1e-10),
        "mean_bounded_slowdown": np.allclose(
            expected.mean_bounded_slowdown_reference,
            expected.mean_bounded_slowdown_run, rtol=1e-10, atol=1e-8),
        "R_K_percent": np.allclose(expected.R_K_percent_reference, expected.R_K_percent_run,
                                   rtol=1e-10, atol=1e-10),
    }
    if not all(checks.values()):
        raise AssertionError(f"Table 2 verification failed: {checks}")

    result_dir = results / "verification"
    result_dir.mkdir(parents=True, exist_ok=True)
    expected.to_csv(result_dir / "ocrbf_table2_verification.csv", index=False)
    audit = {
        "status": "passed",
        "method": "OCR-BF",
        "configurations_run": len(observed),
        "jobs_per_replay": 165652,
        "test_jobs_per_replay": 123541,
        "input_sha256": input_hashes,
        "checks": checks,
        "metric_definition": "R_K is the monitored 20-s active-grid exceedance proportion.",
        "tolerances": {
            "mean_wait_h": "rtol 1e-10, atol 1e-10",
            "mean_bounded_slowdown": "rtol 1e-10, atol 1e-8",
            "R_K_percent": "rtol 1e-10, atol 1e-10"
        }
    }
    (result_dir / "ocrbf_table2_verification.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(expected[[
        "budget_kw", "alpha", "mean_wait_h_run",
        "mean_bounded_slowdown_run", "R_K_percent_run"
    ]].to_string(index=False))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
