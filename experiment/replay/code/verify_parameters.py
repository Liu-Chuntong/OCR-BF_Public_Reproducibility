"""Check frozen code parameters against the manuscript Table 2 run records."""

import json
import numpy as np
import pandas as pd

from paper_config import BASELINES, EASY_MARGINS, KS_MULTIPLIERS, PRIMARY, ROOT


def main():
    primary = PRIMARY
    frozen = json.loads(
        (ROOT / "experiment" / "calibration" / "results_final" / "frozen_config.json")
        .read_text(encoding="utf-8")
    )
    expected_gain = primary["feedback_gain_by_budget_kw"]
    assert frozen["selected_gain"]["1"] == expected_gain
    assert primary["capacity_nodes"] == 980
    assert primary["monitor_interval_seconds"] == 20
    assert primary["candidate_window"] == 64
    assert primary["branch_and_bound_expansion_limit"] == 256
    assert primary["initial_margin_w_per_effective_node"] == 50
    assert primary["margin_bounds_w_per_effective_node"] == [-400, 3000]

    strong = json.loads(
        (ROOT / "experiment" / "calibration" / "results_final" / "strong_frozen_config.json")
        .read_text(encoding="utf-8")
    )
    for method in ("GLOBAL-RC20", "SCAR-RC20"):
        assert strong[method] == BASELINES[method]["gain_by_budget_kw"]
    for method in ("DPB-BF", "MIR-BF"):
        assert BASELINES[method]["feedback_gain_by_budget_kw"] == expected_gain

    ks = pd.read_csv(ROOT / "artifacts" / "external_baseline_results" / "D10_new_baselines.csv")
    ks = ks[ks.method.eq("KS-Stretch")]
    easy = pd.read_csv(ROOT / "artifacts" / "baseline_calibration" / "test.csv")
    easy = easy[easy.protocol.eq("pooled") & easy.method.eq("EASY-Fixed")]
    scenarios = {(b, a) for b in primary["budgets_kw"] for a in primary["risk_targets"]}
    for frame, column, values in (
        (ks, "policy_parameter", KS_MULTIPLIERS),
        (easy, "parameter", EASY_MARGINS),
    ):
        observed = frame.set_index(["budget_kw", "alpha"])[column]
        assert observed.index.is_unique and set(observed.index) == scenarios == values.keys()
        for key, value in values.items():
            assert np.isclose(observed.loc[key], value, atol=1e-12, rtol=0)

    print("The Section V-C and Table S4 settings match the frozen gains and all 18 external parameter cells.")


if __name__ == "__main__":
    main()
