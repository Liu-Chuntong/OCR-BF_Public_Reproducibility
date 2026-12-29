"""Complete the Table 9 protocol at 650 kW for 1%, 2%, and 5% risk targets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
from pathlib import Path

import numpy as np
import pandas as pd

import run_d14 as d14
import run_power_stress as stress
from report_d14 import compare, format_xlsx


RESULTS = d14.OUT.parent
OUT = RESULTS / "Table9_650kW_risk_targets"
KEY = ["group", "target_pct", "scenario", "seed"]
METHODS = d14.METHODS
TELEMETRY = list(dict.fromkeys(case[0] for case in d14.TELEMETRY))
POWER = list(stress.CASES)


def run_telemetry(target):
    dest = OUT / f"telemetry_{target}"
    (dest / "schedules").mkdir(parents=True, exist_ok=True)
    for i, method in enumerate(METHODS):
        path = dest / f"B_{method}.csv"
        if not path.is_file():
            d14.worker(("B", i), budget_kw=650, risk_target=target / 100, out=dest)
        frame = pd.read_csv(path)
        assert len(frame) == len(d14.TELEMETRY)
        assert frame.alpha.eq(target / 100).all() and frame.budget_kw.eq(650).all()
        np.testing.assert_array_equal(frame.archived_starts_verified, frame.scenario.eq("Clean"))


def run_power(target):
    dest = OUT / f"power_{target}"
    dest.mkdir(parents=True, exist_ok=True)
    jobs, a = stress.rb.load()
    assert jobs.role.value_counts().to_dict() == {"test": 123541, "calibration": 42111}
    test = np.flatnonzero(jobs.role.eq("test").to_numpy())
    original = a[-1]
    for name, (kind, value) in stress.CASES.items():
        for seed in stress.SEEDS if kind == 2 else (0,):
            path = dest / f"{name}_{seed}.csv"
            if path.is_file():
                continue
            plant = original
            if kind:
                plant, audit = stress.change_plant(original, a[7], a[8], test, kind, value, seed)
                assert np.isfinite(plant).all() and np.min(plant) >= 0
                assert audit[:, 1].sum() > 0 and np.nanmax(audit[:, 8]) < 1e-5
            arrays = [*a[:-1], plant]
            rows = []
            for method in METHODS:
                internal = stress.ADAPTIVE[method]
                result, _ = stress.rb.invoke(internal, jobs, arrays, 650, target / 100)
                starts = result[0]
                if not kind:
                    archive = stress.rb.RESULTS / "full/schedules" / f"{internal}_B650_a{target/100:.2f}_phase.parquet"
                    np.testing.assert_array_equal(starts, stress.checked_archive(jobs, archive))
                rows.append(dict(scenario=name, seed=seed, budget_kw=650, target_pct=target,
                                 method=method, **stress.score(jobs, arrays, starts, 650, target / 100, result)))
                del result, starts
            tmp = path.with_suffix(".tmp")
            pd.DataFrame(rows).to_csv(tmp, index=False)
            tmp.replace(path)
            del arrays, plant
            gc.collect()
            print("Power", target, name, seed, "risk_pct", f"{rows[0]['risk_pct']:.5f}",
                  "wait_h", f"{rows[0]['wait_h']:.4f}", flush=True)


def load():
    old_tele = pd.read_csv(RESULTS / "Table9_telemetry_budget_extension/runs.csv").query("budget_kw == 650")
    old_power = pd.read_csv(stress.OUT / "results.csv").query("budget_kw == 650")
    frames = []
    for t in (1, 2, 5):
        if t == 2:
            telemetry, power = old_tele.copy(), old_power.copy()
        else:
            telemetry = pd.concat([pd.read_csv(OUT / f"telemetry_{t}" / f"B_{m}.csv") for m in METHODS])
            power = pd.concat([pd.read_csv(p) for p in sorted((OUT / f"power_{t}").glob("*.csv"))])
        assert telemetry.alpha.eq(t / 100).all() and power.target_pct.eq(t).all()
        for group, frame in (
            ("Telemetry", telemetry.rename(columns={"jobs": "test_jobs", "exceedances": "exceeding"})),
            ("Job power", power.assign(risk=power.risk_pct / 100, slow=power.slowdown)),
        ):
            columns = ["scenario", "seed", "method", "test_jobs", "K", "exceeding", "risk", "feasible", "wait_h", "slow"]
            table = frame.loc[frame.method.isin(METHODS), columns].copy()
            table["group"], table["target_pct"] = group, t
            assert table.test_jobs.eq(123541).all()
            np.testing.assert_allclose(table.risk, table.exceeding / table.K, atol=1e-14, rtol=0)
            np.testing.assert_array_equal(table.feasible, table.exceeding / table.K <= t / 100)
            assert not table.duplicated([*KEY, "method"]).any()
            expected = ({(c[0], c[4]) for c in d14.TELEMETRY} if group == "Telemetry"
                        else {(name, seed) for name, (kind, _) in stress.CASES.items()
                              for seed in (stress.SEEDS if kind == 2 else (0,))})
            for m in METHODS:
                actual = set(table.loc[table.method.eq(m), ["scenario", "seed"]].itertuples(index=False, name=None))
                assert actual == expected, (group, t, m, expected - actual)
            frames.append(table)
    result = pd.concat(frames, ignore_index=True)
    assert len(result) == 570
    return result


def aggregate(frame):
    comparisons = compare(frame, KEY, ["wait_h", "slow"])
    gains = comparisons.pivot(index=KEY, columns="metric", values="gain_pct").reset_index()
    gains.columns.name = None
    gains = gains.rename(columns={"wait_h": "G_wait_pct", "slow": "G_slow_pct"})
    ranks = comparisons.pivot(index=KEY, columns="metric", values="result").reset_index()
    ranks.columns.name = None
    ranks["both_best"] = ranks.wait_h.eq("Win") & ranks.slow.eq("Win")
    ours = (frame[frame.method.eq("OCR-BF")].merge(gains, on=KEY, validate="one_to_one")
            .merge(ranks[KEY + ["both_best"]], on=KEY, validate="one_to_one"))
    rows = ours.groupby(KEY[:-1], sort=False).agg(
        runs=("risk", "size"), feasible_runs=("feasible", "sum"), both_best=("both_best", "sum"),
        risk_min=("risk", "min"), risk_max=("risk", "max"),
        mean_wait_h=("wait_h", "mean"), mean_slowdown=("slow", "mean"),
        G_wait_pct=("G_wait_pct", "mean"), G_slow_pct=("G_slow_pct", "mean"),
        gains_with_reference=("G_wait_pct", "count")).reset_index()
    totals = (ours[~ours.scenario.eq("Clean")].groupby(["group", "target_pct"])
              .agg(runs=("risk", "size"), feasible_runs=("feasible", "sum"), both_best=("both_best", "sum"),
                   risk_min=("risk", "min"), risk_max=("risk", "max"),
                   wait_min=("wait_h", "min"), wait_max=("wait_h", "max")).reset_index())
    return rows, totals, comparisons


def publish():
    frame = load()
    rows, totals, comparisons = aggregate(frame)
    for name, table in (("table_summary", rows), ("target_summary", totals), ("runs", frame), ("comparisons", comparisons)):
        table.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    format_xlsx({"Table summary": rows, "Target summary": totals,
                 "Run detail": frame, "Paired comparisons": comparisons},
                OUT / "Table9_650kW_all_targets.xlsx")
    print(totals.to_string(index=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, choices=(1, 2), default=2)
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args()
    if not args.report_only:
        stress.self_check()
        with ProcessPoolExecutor(args.workers) as pool:
            # Start the longer jobs first, and keep memory use bounded.
            jobs = [pool.submit(f, target) for f in (run_power, run_telemetry) for target in (1, 5)]
            for task in jobs:
                task.result()
    publish()


if __name__ == "__main__":
    main()
