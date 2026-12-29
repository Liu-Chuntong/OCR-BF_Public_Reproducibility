"""Compute D10 primary-reconstruction statistics for KS-Stretch and EASY-Fixed."""
import argparse
import numpy as np
import pandas as pd

from replay_exceedance import BUDGETS, CUT, STEP, rb
from independent_power import grid_power
from exceedance_duration import integrate
from paper_config import BASELINES, EASY_MARGINS, KS_MULTIPLIERS, PRIMARY
from run_external_baselines import stretch_schedule
from tune_external_baselines import easy_schedule


ROOT = rb.ROOT.parent / "artifacts"
OUT = ROOT / "external_baseline_results"
TARGETS = (.01, .02, .05)
METHODS = ("KS-Stretch", "EASY-Fixed")


def schedule(method, budget, alpha, jobs, arrays):
    if method == "KS-Stretch":
        policy_value = KS_MULTIPLIERS[(budget, alpha)]
        starts = stretch_schedule(
            *arrays[:6], budget * 1000.0, PRIMARY["capacity_nodes"], policy_value
        )
        policy_field = "z"
    else:
        policy_value = EASY_MARGINS[(budget, alpha)]
        allowance = budget * 1000.0 / (1.0 + policy_value)
        starts = easy_schedule(*arrays[:5], allowance, BASELINES[method]["window"], False)
        policy_field = "margin"
    assert len(starts) == len(jobs) and np.isfinite(starts).all()
    return starts, policy_field, policy_value


def forced_solo(jobs, arrays, starts, budget, margin):
    """EASY's idle-platform exception is implicit in its scheduler, not logged."""
    cap = budget * 1000.
    allowance = cap / (1 + margin)
    candidate = arrays[4] > allowance
    forced = np.zeros(len(starts), dtype=bool)
    # A job above the singleton allowance can only be admitted by EASY at an idle platform.
    # Verify this directly from its complete runtime interval.
    ends = starts + arrays[1]
    starts_order = np.argsort(starts)
    live = []
    checked = 0
    for j in starts_order:
        live = [q for q in live if ends[q] > starts[j]]
        if candidate[j]:
            if not live:
                forced[j] = True
            else:
                raise AssertionError("EASY scheduled an over-allowance job with another active job")
            checked += 1
        live.append(j)
    assert checked == int(candidate.sum())
    return forced


args_reconstruction = "phase"


def measure(method, budget, alpha, jobs, arrays):
    starts, field, setting = schedule(method, budget, alpha, jobs, arrays)
    cap = budget * 1000.
    fixed = args_reconstruction == "interval20"
    power, nodes = grid_power(starts, arrays[1], arrays[3], *arrays[7:10], int(fixed))
    active = (nodes[CUT:] > 0)
    reading = power[CUT:]
    exceed = active & (reading > cap)
    excess = (reading[exceed] - cap) / 1000.
    pct = 100 * excess / budget
    first = np.flatnonzero(np.diff(np.r_[False, exceed, False].astype(np.int8)) == 1)
    end = np.flatnonzero(np.diff(np.r_[False, exceed, False].astype(np.int8)) == -1)
    lengths = end - first
    seconds, trace_peak, excess_ws, exact_grid = integrate(
        starts, arrays[1], *arrays[7:10], fixed, cap, CUT, len(power))
    boundary_rounding_diffs = int(np.count_nonzero(exact_grid[CUT:] != power[CUT:]))
    boundary_indicator_flips = int(np.count_nonzero(
        (exact_grid[CUT:] > cap) != (power[CUT:] > cap)))
    forced = np.zeros(len(starts), dtype=bool)
    if method == "EASY-Fixed":
        forced = forced_solo(jobs, arrays, starts, budget, setting)
    test = jobs.role.eq("test").to_numpy()
    test_starts = starts >= CUT * STEP
    forced_test = forced & test_starts
    direct_points = 0
    forced_trace_seconds = 0.
    forced_grid_points = 0
    for j in np.flatnonzero(forced_test):
        lo = max(CUT, int(np.ceil(starts[j] / STEP)))
        hi = int(np.ceil((starts[j] + arrays[1][j]) / STEP))
        idx = np.arange(lo, hi)
        local_exceed = power[idx] > cap
        forced_grid_points += int(local_exceed.sum())
        direct_points += int(local_exceed.sum())
        left = starts[j]
        for s in range(arrays[8][j]):
            right = starts[j] + (s + 1) * arrays[1][j] / arrays[8][j]
            if right > CUT*STEP and arrays[9][arrays[7][j]+s] > cap:
                forced_trace_seconds += right - max(left, CUT*STEP)
            left = right
    lengths_sorted = np.sort(lengths)
    p95_ticks = int(lengths_sorted[int(np.ceil(.95*len(lengths)))-1]) if len(lengths) else 0
    result = dict(
        method=method, reconstruction=args_reconstruction, budget_kw=budget,
        alpha=alpha, policy_parameter=setting,
        policy_parameter_type=field, K=int(active.sum()), exceedances=int(exceed.sum()),
        risk=float(exceed.sum()/active.sum()), feasible=bool(exceed.sum()/active.sum() <= alpha),
        mean_wait_h=float(np.mean((starts-arrays[0])[test])/3600),
        mean_bounded_slowdown=float(np.mean(((starts-arrays[0])[test]+arrays[1][test]) /
                                              np.maximum(arrays[1][test], 60.))),
        mean_excess_kw=float(excess.mean()), median_excess_kw=float(np.median(excess)),
        p95_excess_kw=float(np.percentile(excess, 95)), max_excess_kw=float(excess.max()),
        mean_excess_pct=float(pct.mean()), median_excess_pct=float(np.median(pct)),
        p95_excess_pct=float(np.percentile(pct, 95)), max_excess_pct=float(pct.max()),
        grid_duration_h=float(exceed.sum()*STEP/3600), trace_duration_h=float(seconds/3600),
        trace_max_excess_kw=float(trace_peak/1000), trace_excess_energy_kWh=float(excess_ws/3.6e6),
        episodes=int(len(lengths)), episode_p95_ticks=p95_ticks,
        max_episode_ticks=int(lengths.max()) if len(lengths) else 0,
        full_solo_admissions=int(forced.sum()), test_solo_admissions=int(forced_test.sum()),
        solo_grid_exceedances=forced_grid_points, solo_direct_exceedances=direct_points,
        solo_trace_duration_s=float(forced_trace_seconds),
        boundary_rounding_diffs=boundary_rounding_diffs,
        boundary_indicator_flips=boundary_indicator_flips,
        test_jobs=int(test.sum()), full_jobs=len(jobs),
    )
    assert result["solo_direct_exceedances"] <= result["exceedances"]
    return result


def main():
    global args_reconstruction
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budgets", nargs="+", type=int, choices=(350, 500, 650),
                        default=[350, 500, 650])
    parser.add_argument("--reconstruction", choices=("phase", "interval20"), default="phase")
    args = parser.parse_args()
    args_reconstruction = args.reconstruction
    OUT.mkdir(parents=True, exist_ok=True)
    jobs, arrays = rb.load()
    assert len(jobs) == 165652 and int(jobs.role.eq("test").sum()) == 123541
    rows = []
    for budget in args.budgets:
        for alpha in TARGETS:
            for method in METHODS:
                print("START", method, budget, alpha, flush=True)
                row = measure(method, budget, alpha, jobs, arrays)
                rows.append(row)
                print({k: row[k] for k in ("method", "alpha", "risk", "mean_excess_kw",
                      "max_excess_kw", "grid_duration_h", "trace_duration_h",
                      "episodes", "episode_p95_ticks", "max_episode_ticks",
                      "full_solo_admissions", "test_solo_admissions",
                      "solo_grid_exceedances", "solo_trace_duration_s")}, flush=True)
    result = pd.DataFrame(rows)
    assert len(result) == len(args.budgets)*len(TARGETS)*len(METHODS)
    path = OUT / ("D10_new_baselines_interval20.csv" if args.reconstruction == "interval20"
                  else "D10_new_baselines.csv")
    if path.exists() and set(args.budgets) != {350, 500, 650}:
        previous = pd.read_csv(path)
        previous = previous[~previous.budget_kw.isin(args.budgets)]
        result = pd.concat([previous, result], ignore_index=True)
    result = result.sort_values(["budget_kw", "alpha", "method"]).reset_index(drop=True)
    result.to_csv(path, index=False)
    print("Saved", path)


if __name__ == "__main__":
    main()
