"""July-only calibration, frozen selections, then complete D3 PM100 test replays."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import time

import numpy as np
import pandas as pd
from numba import njit

import run_external_baselines as base
from run_external_baselines import rb, CAPACITY, CUT, BUDGETS, TARGETS, grid_power


OUT = base.OUT.parent / "baseline_calibration"
EASY, KS, KSR, FREE = "EASY-Fixed", "KS-Stretch", "KS-Stretch+Reserve", base.UNCAPPED
LEGACY = "Fixed-Aging"
WINDOWS = (16, 32, 64, 128, 256)
SAFE = .8
STEP = 20


@njit(cache=True)
def easy_schedule(arrivals, runtime, limits, nodes, mu, cap, window, original=False):
    """FCFS head reservation and first-fit scan, including residual capacity at reservation."""
    n = len(nodes)
    st = np.full(n, -1.)
    ends, wall = np.zeros(n), np.zeros(n)
    nxt, prev = np.full(n, -1, np.int64), np.full(n, -1, np.int64)
    running = np.empty(CAPACITY, np.int64)
    release = np.empty(CAPACITY)
    head, tail, i, done, count, used = -1, -1, 0, 0, 0, 0
    charge = 0.
    while done < n:
        now = arrivals[i] if i < n else np.inf
        for k in range(count):
            now = min(ends[running[k]], now)
        assert np.isfinite(now)
        k = 0
        while k < count:
            j = running[k]
            if ends[j] == now:
                charge -= mu[j]
                used -= nodes[j]
                count -= 1
                running[k] = running[count]
                done += 1
            else:
                k += 1
        if count == 0:
            charge = 0.
        while i < n and arrivals[i] == now:
            if head < 0:
                head = i
            else:
                nxt[tail] = i
            prev[i] = tail
            tail = i
            i += 1
        j, visited, first = head, 0, head
        reserved = -1
        spare_n, spare_p, until = 0, 0., 0.
        while j >= 0 and visited < window and used < CAPACITY:
            k = nxt[j]
            visited += 1
            fits = used+nodes[j] <= CAPACITY and (charge+mu[j] <= cap+1.e-7 or count == 0)
            if not fits and reserved < 0 and (not original or j == first):
                assert count > 0
                reserved = j
                for z in range(count):
                    release[z] = max(now+STEP, wall[running[z]])
                spare_n = CAPACITY-used-nodes[j]
                spare_p = cap-charge-mu[j]
                for z in np.argsort(release[:count]):
                    q = running[z]
                    spare_n += nodes[q]
                    spare_p += mu[q]
                    until = release[z]
                    if spare_n >= 0 and spare_p >= -1.e-7:
                        break
                # An oversized head may start only when all running jobs have left.
                if mu[j] > cap:
                    spare_n, spare_p = 0, 0.
                assert spare_n >= 0 and spare_p >= -1.e-7
            elif fits:
                overlaps = reserved >= 0 and now+limits[j] > until
                if not overlaps or (not original and nodes[j] <= spare_n and mu[j] <= spare_p+1.e-7):
                    if overlaps:
                        spare_n -= nodes[j]
                        spare_p -= mu[j]
                    p = prev[j]
                    if p < 0:
                        head = k
                    else:
                        nxt[p] = k
                    if k < 0:
                        tail = p
                    else:
                        prev[k] = p
                    st[j] = now
                    ends[j], wall[j] = now+runtime[j], now+limits[j]
                    running[count] = j
                    count += 1
                    used += nodes[j]
                    charge += mu[j]
            j = k
    return st


def data(cal):
    jobs, a = rb.load(calibration=cal)
    if cal:
        mask = jobs.end_time.lt(rb.TEST).to_numpy()
        jobs = jobs.loc[mask].reset_index(drop=True)
        a = [x[mask] for x in a[:-1]]+[a[-1]]
        assert len(jobs) == 41983 and jobs.end_time.max() < rb.TEST
    else:
        assert jobs.role.value_counts().to_dict() == {"test":123541, "calibration":42111}
    return jobs, a


def candidates(method, budget, a):
    if method == FREE:
        return [(window, 0., 0.) for window in WINDOWS]
    cap = budget*1000.
    mu, sigma = a[4], a[5]
    if method in (EASY, LEGACY):
        return [(64, float(x), 0.) for x in np.round(np.arange(.10, .85, .025), 3)]
    # Keep at least 2% room above the largest individual July admission cost.
    if method == KS:
        zmax = np.min((cap*.98-mu)/sigma)
        grid = list(np.linspace(.5, zmax, 27)) + [1., 2., 3.]
        return [(0, 0., round(float(z), 6)) for z in sorted(grid)]
    options = []
    for z in (1., 2., 3.):
        max_reserve = min(.5, 1.-np.max(mu+z*sigma)/(cap*.98))
        options += [(0, round(float(x), 6), z) for x in np.linspace(0, max_reserve, 10)]
    return options


def evaluate(method, budget, params, jobs, a, cal, original=False):
    window, factor, z = params
    cap = budget*1000. if budget else np.inf
    cutoff = 0 if cal else CUT
    if method in (KS, KSR):
        allowance = cap*(1.-factor)
        if np.max(a[4]+z*a[5]) > allowance:
            raise ValueError(f"Blocked singleton: {method} {budget} {params}")
        st = base.stretch_schedule(*a[:6], allowance, CAPACITY, z)
    elif method == LEGACY:
        # Match the old 'Fixed15' dispatch exactly, varying only its mean multiplier.
        allowance = cap/(1.+factor)
        st, _, _, _, diag, _ = rb.simulate(
            *a, 1, CAPACITY, allowance, .05, 0., np.zeros((10, rb.N_BINS)),
            CUT*20., a[0][-1], 0, record_trace=False)
        assert diag[2] == np.count_nonzero(a[4] > allowance)
    else:
        allowance = cap/(1.+factor)
        st = easy_schedule(*a[:5], allowance, window, original)
    audit = rb.independent_audit(st, jobs)
    assert np.all(np.isfinite(st)) and len(st) == audit["jobs_checked"]
    power, used = grid_power(st, a[1], a[3], *a[7:10], 0)
    active = power[cutoff:][used[cutoff:] > 0]
    assert len(active) and np.all(np.isfinite(active))
    mask = np.ones(len(jobs), bool) if cal else jobs.role.eq("test").to_numpy()
    waits = (st-a[0])[mask]
    rt = a[1][mask]
    row = dict(method=method, budget_kw=budget, window=window, parameter=factor, z=z,
               jobs=len(st), scored_jobs=int(mask.sum()), wait_h=waits.mean()/3600,
               slowdown=np.mean((waits+rt)/np.maximum(rt, 60.)), K=len(active),
               peak_nodes=audit["peak_nodes_independent"], peak_kw=active.max()/1000,
               forced_solo=int(np.sum(a[4] > allowance)),
               drain_h=(np.max(st+a[1])-a[0][-1])/3600.)
    if budget:
        e = int(np.sum(active > cap))
        row.update(allowance_kw=allowance/1000, exceedances=e, risk=e/len(active))
        if cal:
            # Worst of the first four full weeks: check sensitivity to July load shifts.
            block = 7*86400//STEP
            week = []
            for start in range(0, 4*block, block):
                s = slice(start, start+block)
                week.append(np.count_nonzero(power[s] > cap)/np.count_nonzero(used[s]))
            row["worst_week"] = max(week)
    else:
        for b in BUDGETS:
            row[f"risk_ex_post_{b}"] = np.mean(active > b*1000)
    return row, st


def calibrate(task):
    method, b = task
    jobs, a = data(True)
    options = candidates(method, b, a)
    t = time.perf_counter()
    rows = []
    for params in options:
        row, _ = evaluate(method, b, params, jobs, a, True)
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT/"calibration"/f"{method}_{b}.csv", index=False)
    print("July", method, b, len(frame), "min risk", frame.risk.min() if b else "-",
          f"{time.perf_counter()-t:.1f}s", flush=True)
    return frame


def choose(df, target, robust=False):
    if target:
        score = df[["risk","worst_week"]].max(axis=1) if robust else df.risk
        valid = df[score <= SAFE*target]
        status = "guarded"
        if valid.empty:
            valid, status = df[score <= target], "nominal"
        if valid.empty:
            valid, status = df[score == score.min()], "min_risk_only"
    else:
        valid, status = df, "service_only"
    pick = valid.sort_values(["wait_h","slowdown","window","parameter","z"]).iloc[0]
    return dict(protocol="weekly" if robust else "pooled",
                method=pick.method, budget_kw=int(pick.budget_kw), alpha=target,
                window=int(pick.window), parameter=float(pick.parameter), z=float(pick.z),
                rule=status, cal_risk=float(pick.risk) if target else None,
                cal_wait_h=float(pick.wait_h), cal_slowdown=float(pick.slowdown))


def freeze(workers):
    design = dict(eligible="July submissions with historical completion before 2020-08-01 UTC",
                  evaluation="replay eligible calibration jobs to drain; no August arrivals or historical labels",
                  safety_ratio=SAFE, rule="minimum wait then bounded slowdown, guarded > nominal > minimum risk",
                  easy_windows=list(WINDOWS), targets=list(TARGETS), budgets_kw=list(BUDGETS),
                  power_evaluation="20s, duration-normalized samples, active post-dispatch, test plus drain",
                  calibration_priority="each baseline independently, per budget and risk target",
                  weekly_check="same rule with max(pooled, weeks 1-4), reported separately, never chosen on test")
    (OUT/"protocol.json").write_text(json.dumps(design, indent=2), encoding="utf8")
    tasks = [(m,b) for b in BUDGETS for m in (EASY, KS, KSR, LEGACY)]+[(FREE,0)]
    with ProcessPoolExecutor(workers) as pool:
        trials = list(pool.map(calibrate, tasks))
    picks = []
    for df in trials:
        for alpha in (TARGETS if df.budget_kw.iloc[0] else [0.]):
            picks.append(choose(df, alpha))
            if alpha:
                picks.append(choose(df, alpha, True))
    pd.concat(trials, ignore_index=True).to_csv(OUT/"calibration_grid.csv",index=False)
    text = json.dumps(picks,indent=2,allow_nan=False).encode()
    (OUT/"frozen.json").write_bytes(text)
    print("Frozen", hashlib.sha256(text).hexdigest(), flush=True)


def test_one(key):
    method, budget, window, factor, z = key
    jobs, a = data(False)
    row, starts = evaluate(method, budget, (window,factor,z), jobs, a, False)
    label = f"{method}_B{budget}_M{window}_p{factor:g}_z{z:g}"
    pd.DataFrame(dict(source_row=jobs.source_row, start_s=starts)).to_parquet(
        OUT/"schedules"/(label+".parquet"),index=False)
    print("Test", label, "wait",round(row["wait_h"],4), "risk", row.get("risk"),flush=True)
    return row


def full_test(workers):
    path = OUT/"frozen.json"
    text = path.read_bytes()
    picks = pd.DataFrame(json.loads(text))
    keys = ["method","budget_kw","window","parameter","z"]
    tasks = list(picks[keys].drop_duplicates().itertuples(index=False, name=None))
    defaults = [(EASY, b, 64, .15, 0.) for b in BUDGETS]
    defaults += [(LEGACY, b, 64, .15, 0.) for b in BUDGETS]
    defaults += [(KS, b, 0, 0., 2.) for b in BUDGETS]+[(FREE, 0, 64, 0., 0.)]
    tasks += [x for x in defaults if x not in tasks]
    with ProcessPoolExecutor(workers) as pool:
        runs = pd.DataFrame(pool.map(test_one, tasks))
    runs.to_csv(OUT/"test_unique.csv",index=False)
    pd.DataFrame(defaults, columns=keys).merge(runs,on=keys,validate="one_to_one").to_csv(
        OUT/"same_rule_defaults.csv",index=False)
    metrics = picks.merge(runs,on=keys,validate="many_to_one")
    metrics["feasible"] = metrics.risk <= metrics.alpha
    assert path.read_bytes() == text
    metrics[metrics.method != FREE].dropna(axis=1,how="all").to_csv(OUT/"test.csv",index=False)
    metrics[metrics.method == FREE].drop(columns=["feasible","alpha","budget_kw"]).dropna(
        axis=1,how="all").to_csv(OUT/"uncapped.csv",index=False)
    print("Frozen settings unchanged. Replays:",len(runs),flush=True)


def original_control():
    # Hold the previous node-only reservation semantics fixed for a window-only comparison.
    jobs, a = data(True)
    trials = pd.DataFrame([evaluate(FREE, 0, (w,0.,0.), jobs, a, True, True)[0] for w in WINDOWS])
    trials.to_csv(OUT/"original_uncapped_july.csv",index=False)
    choice = choose(trials, 0.)
    (OUT/"original_uncapped_frozen.json").write_text(json.dumps(choice,indent=2),encoding="utf8")
    jobs, a = data(False)
    records = []
    for w in sorted({64,choice["window"]}):
        row, starts = evaluate(FREE, 0, (w,0.,0.), jobs, a, False, True)
        if w == 64:
            archived = pd.read_parquet(base.OUT/"schedules"/"EASY-Uncapped_no_cap.parquet")
            np.testing.assert_array_equal(archived.source_row, jobs.source_row)
            np.testing.assert_array_equal(archived.start_s, starts)
        row["method"] = "Original node-only reference"
        row["selected"] = w == choice["window"]
        records.append(row)
        pd.DataFrame(dict(source_row=jobs.source_row,start_s=starts)).to_parquet(
            OUT/"schedules"/f"Original-Uncapped_M{w}.parquet",index=False)
    pd.DataFrame(records).to_csv(OUT/"original_uncapped.csv",index=False)
    print(pd.DataFrame(records).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all","calibrate","test","original"),default="all")
    parser.add_argument("--workers",type=int,default=2)
    args = parser.parse_args()
    for folder in ("calibration","schedules"):
        (OUT/folder).mkdir(parents=True,exist_ok=True)
    base.self_check()
    if args.stage in ("all","calibrate"):
        freeze(args.workers)
    if args.stage in ("all","test"):
        full_test(args.workers)
    if args.stage in ("all","original"):
        original_control()


if __name__ == "__main__":
    main()
