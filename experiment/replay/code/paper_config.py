"""Load the frozen settings for the primary PM100 replay."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SETTINGS = json.loads((ROOT / "config" / "paper_parameters.json").read_text(encoding="utf-8"))
PRIMARY = SETTINGS["primary_replay"]
BASELINES = SETTINGS["table2_baselines"]


def scenario_values(method, field):
    """Return a parameter indexed by budget (kW) and risk target."""
    return {
        (int(budget), float(target)): value
        for budget, targets in BASELINES[method][field].items()
        for target, value in targets.items()
    }


KS_MULTIPLIERS = scenario_values("KS-Stretch", "gaussian_multiplier_by_budget_kw_and_target")
EASY_MARGINS = scenario_values("EASY-Fixed", "prediction_margin_ratio_by_budget_kw_and_target")
