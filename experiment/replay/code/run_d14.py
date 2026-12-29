"""D14 closed-loop experiments using frozen PM100 workload and prediction files."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import itertools
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import norm

import run_batch as rb
from d14_kernel import independent_grid, replay, solve_pools


OUT = rb.ROOT.parent / "artifacts/heterogeneity_and_telemetry"
METHODS = ["OCR-BF", *rb.METHODS[1:]]
CUT = (rb.TEST-rb.EPOCH).total_seconds()
TARGETS = (.01, .02, .05)
OPERATING = (("Tight", .65, 350), ("Middle", .80, 500), ("Loose", .95, 650))
SEEDS = tuple(range(20261401, 20261406))
TELEMETRY = [
    ("Clean", 20, 0, 0., 0),
    ("H40", 40, 0, 0., 0), ("H60", 60, 0, 0., 0),
    ("D20", 20, 20, 0., 0), ("D60", 20, 60, 0., 0),
    *[(f"Loss{int(100*rate)}", 20, 0, rate, seed)
      for rate in (.05, .10) for seed in SEEDS],
    ("Burst60", 20, 0, 0., 0),
]


def load():
    jobs, arrays = rb.load()
    duration = jobs.pred_runtime_s.to_numpy(float)
    test = jobs.role.eq("test").to_numpy()
    gpu = jobs.num_gpus_req.gt(0).to_numpy(np.int64)
    assert jobs.role.value_counts().to_dict() == {"test": 123541, "calibration": 42111}
    return jobs, arrays, duration, test, gpu


def coefficients(method, tier):
    if method < 3:
        data = json.loads((rb.OLD / "frozen_config.json").read_text(encoding="utf-8"))
        return data["selected_gain"]["1"][str(tier)]
    data = json.loads((rb.OLD / "strong_frozen_config.json").read_text(encoding="utf-8"))
    return data[METHODS[method]][str(tier)]


def prior():
    h = np.zeros((10, rb.N_BINS))
    edges = rb.RESIDUAL_MIN+np.arange(rb.N_BINS+1)*rb.BIN_WIDTH
    h[0] = 64*np.diff(norm.cdf(edges))
    return h


def loss_mask(arrival, period, rate, seed, scenario):
    n = int((arrival[-1]+180*86400)//period)+2
    if rate:
        return np.random.default_rng(seed).random(n) < rate
    ticks = np.arange(n)
    return (ticks % (1800//period) < 60//period) if scenario == "Burst60" else np.zeros(n, bool)


def run(arr, duration, pool, cap, scales, method, budget, alpha, tier, loss, h, d):
    # Keep the original SCAR context threshold but classify the transformed predictions.
    inputs = list(arr)
    inputs[4] = arr[4]*scales[pool]
    inputs[5] = arr[5]*scales[pool]
    if method == 4 and scales[0] != 1.:
        summary = json.loads((rb.ROOT/"results/prediction_summary.json").read_text(encoding="utf-8"))
        threshold = summary["low_power_threshold_w_per_node"]
        inputs[6] = (inputs[4]/arr[3] < threshold).astype(np.int64)
    return replay(*inputs, duration, pool, cap, scales, method, budget, alpha,
                  coefficients(method, tier), prior(), h, d, loss, CUT)


def audit_capacity(starts, finish, nodes, pool, caps):
    for k, cap in enumerate(caps):
        subset = pool == k
        if not np.any(subset):
            continue
        t = np.r_[starts[subset], finish[subset]]
        delta = np.r_[nodes[subset], -nodes[subset]]
        running = np.cumsum(delta[np.lexsort((delta, t))])
        assert running.min() >= 0 and running.max() <= cap and running[-1] == 0


def evaluate(arr, starts, test, gpu, pool, scales, caps, budget, alpha, h, counts):
    assert np.isfinite(starts).all() and (starts >= arr[0]).all()
    audit_capacity(starts, starts+arr[1], arr[3], pool, caps)
    grid, occupied = independent_grid(starts, arr[1], arr[3], *arr[7:10], pool, scales, 20)
    k = int(CUT//20)
    test_power, used = grid[k:], occupied[:, k:]
    active = used.sum(axis=0) > 0
    violation = active & (test_power > budget)
    e = int(violation.sum())
    K = int(active.sum())
    if h == 20:
        np.testing.assert_array_equal(counts, [K, e])
    risk = e/K
    wait = starts-arr[0]
    slow = (wait+arr[1])/np.maximum(arr[1], 60.)
    excess = (test_power[violation]-budget)/1000
    edges = np.diff(np.r_[False, violation, False].astype(np.int8))
    runs = np.flatnonzero(edges == -1)-np.flatnonzero(edges == 1)
    assert runs.sum() == e
    data = {"K": K, "exceedances": e, "risk": risk, "feasible": risk <= alpha,
            "grid_duration_h": e*20/3600, "mean_excess_kw": excess.mean() if e else 0.,
            "max_excess_kw": excess.max(initial=0.), "max_consecutive": runs.max(initial=0),
            "max_pool0_nodes": used[0].max(), "max_pool1_nodes": used[1].max()}
    for suffix, mask in (("", test), ("_cpu", test & (gpu == 0)), ("_gpu", test & (gpu == 1))):
        data.update({f"jobs{suffix}": int(mask.sum()), f"wait_h{suffix}": wait[mask].mean()/3600,
                     f"p95_h{suffix}": np.quantile(wait[mask], .95)/3600, f"slow{suffix}": slow[mask].mean()})
    return data


def setup_a(jobs, arr, duration, test, gpu):
    observed = (~test) & jobs.end_time.lt(rb.TEST).to_numpy()
    work = np.bincount(gpu[observed], weights=arr[1][observed]*arr[3][observed], minlength=2)
    req = [arr[3][(~test) & (gpu == k)].max() for k in range(2)]
    c0 = int(np.clip(round(980*work[0]/work.sum()), req[0], 980-req[1]))
    caps = np.array([c0, 980-c0])
    assert all(np.all(arr[3][gpu == k] <= caps[k]) for k in range(2))
    # Preserve each waveform; scale the CPU-class power level using calibration medians.
    # Fix the hypothetical CPU/GPU median ratio before doing any policy comparisons.
    grid_means = []
    for k in range(2):
        ix = np.flatnonzero(observed & (gpu == k))
        grid_means.append(np.median([arr[9][arr[7][j]:arr[7][j]+arr[8][j]].mean()/arr[3][j] for j in ix]))
    scales = np.array([.65*grid_means[1]/grid_means[0], 1.])
    cal = [x[~test] for x in arr[:-1]]+[arr[-1]]
    st, _, _ = replay(*cal[:4], cal[4]*scales[gpu[~test]], cal[5]*scales[gpu[~test]], *cal[6:],
                      duration[~test], gpu[~test], caps, scales, 2, 1.e12, .02, 0., prior(),
                      20, 0, loss_mask(cal[0], 20, 0, 0, "Clean"), CUT)
    w, occ = independent_grid(st, cal[1], cal[3], *cal[7:10], gpu[~test], scales, 20)
    before = min(len(w), int(CUT//20))
    reference = np.quantile(w[:before][occ[:, :before].sum(axis=0) > 0], .95)
    budgets = [int(round(reference*ratio/1000))*1000 for _, ratio, _ in OPERATING]
    assert sorted(set(budgets)) == budgets
    meta = dict(dataset="PM100 production traces, synthetic typed pools; not a second deployed platform",
                nodes_cpu=int(caps[0]), nodes_gpu=int(caps[1]), cpu_multiplier=float(scales[0]),
                gpu_multiplier=float(scales[1]), design="CPU calibrated per-node median scaled to 65% of GPU median",
                calibration_cpu_w_node=float(grid_means[0]), calibration_gpu_w_node=float(grid_means[1]),
                calibration_cpu_node_seconds=work[0], calibration_gpu_node_seconds=work[1],
                calibration_reference_q95_w=reference,
                calibration_reference="all active observations before test cutoff in uncapped two-pool MIR replay",
                budgets_kw=[b//1000 for b in budgets], workload_jobs_test=int(test.sum()))
    (OUT/"A_design.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    return caps, scales, budgets


def save_run(key, st, out):
    tag = "_".join(str(key[k]) for k in ("experiment", "scenario", "budget_kw", "alpha", "seed", "method"))
    np.save(out / f"{tag}_start_s.npy", st)


def worker(task, *, budget_kw=500, risk_target=.02, out=OUT):
    experiment, method = task
    jobs, arr, duration, test, gpu = load()
    if experiment == "A":
        config = json.loads((OUT/"A_design.json").read_text(encoding="utf8"))
        cap = np.array([config["nodes_cpu"], config["nodes_gpu"]])
        scales = np.array([config["cpu_multiplier"], config["gpu_multiplier"]])
        pool = gpu
        cases = [(name, b*1000, tier, a, 20, 0, 0., 0)
                 for (name, _, tier), b in zip(OPERATING, config["budgets_kw"]) for a in TARGETS]
    else:
        pool, cap = np.zeros_like(gpu), np.array([980, 0])
        scales = np.ones(2)
        cases = [(name, budget_kw*1000, budget_kw, risk_target, h, d, loss, seed)
                 for name, h, d, loss, seed in TELEMETRY]
    rows = []
    for name, budget, tier, alpha, h, d, rate, seed in cases:
        start = time.perf_counter()
        loss = loss_mask(arr[0], h, rate, seed, name)
        st, counts, estimates = run(arr, duration, pool, cap, scales, method, budget, alpha, tier, loss, h, d)
        metrics = evaluate(arr, st, test, gpu, pool, scales, cap, budget, alpha, h, counts)
        verified = experiment == "B" and name == "Clean"
        if verified:
            archived = rb.RESULTS/"full/schedules"/f"{rb.METHODS[method]}_B{tier}_a{alpha:.2f}_phase.parquet"
            old = pd.read_parquet(archived, columns=["source_row", "start_s"])
            np.testing.assert_array_equal(old.source_row, jobs.source_row)
            np.testing.assert_array_equal(st, old.start_s)
        key = dict(experiment=experiment, method=METHODS[method], scenario=name, budget_kw=budget/1000,
                   alpha=alpha, monitor_s=h, added_delay_s=d, loss_rate=rate, seed=seed)
        save_run(key, st, out/"schedules")
        metrics.update(dict(zip(("updates", "dropped_ticks", "received_job_reads", "mean_read_age_s",
                                 "upper_clip", "lower_clip", "forced_starts"), estimates)))
        rows.append(dict(**key, **metrics, archived_starts_verified=verified, seconds=time.perf_counter()-start))
        print(experiment, METHODS[method], name, f"{budget/1000:g} kW", f"target={alpha:.0%}", seed,
              f"risk={metrics['risk']:.5%} waiting={metrics['wait_h']:.4f} h", flush=True)
    pd.DataFrame(rows).to_csv(out/f"{experiment}_{METHODS[method]}.csv", index=False)


def self_check():
    rng = np.random.default_rng(128)
    n = 9
    subsets = (np.arange(2**n)[:, None] >> np.arange(n) & 1).astype(int)
    for _ in range(32):
        nodes, pool = rng.integers(1, 6, n), rng.integers(0, 2, n)
        watt, reward = rng.integers(-4, 16, n).astype(float), rng.random(n)+.01
        cap, budget = rng.integers(1, 15, 2), float(rng.integers(0, 20))
        best = solve_pools(nodes, pool, watt, reward, cap, budget, reward, 4096)
        possible = ((subsets @ (nodes*(pool == 0)) <= cap[0])
                    & (subsets @ (nodes*(pool == 1)) <= cap[1]) & (subsets @ watt <= budget))
        np.testing.assert_allclose(best @ reward, (subsets[possible] @ reward).max())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--stage", choices=["A", "B", "all"], default="all")
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"schedules").mkdir(exist_ok=True)
    self_check()
    if args.check:
        jobs, arr, dr, test, gpu = load()
        pool, caps, scales = np.zeros_like(gpu), np.array([980, 0]), np.ones(2)
        for method in range(len(METHODS)):
            st, c, _ = run(arr, dr, pool, caps, scales, method, 500000., .02, 500,
                           loss_mask(arr[0], 20, 0, 0, "Clean"), 20, 0)
            file = rb.RESULTS/"full/schedules"/f"{rb.METHODS[method]}_B500_a0.02_phase.parquet"
            old = pd.read_parquet(file, columns=["start_s"])
            print(METHODS[method], np.count_nonzero(old.start_s != st), flush=True)
            np.testing.assert_array_equal(st, old.start_s)
            evaluate(arr, st, test, gpu, pool, scales, caps, 500000., .02, 20, c)
        return
    stages = ("A", "B") if args.stage == "all" else (args.stage,)
    if "A" in stages:
        jobs, arr, dr, test, gpu = load()
        setup_a(jobs, arr, dr, test, gpu)
        del jobs, arr, dr, test, gpu
    with ProcessPoolExecutor(args.workers) as pool:
        methods = [METHODS.index(args.method)] if args.method else range(len(METHODS))
        list(pool.map(worker, itertools.product(stages, methods)))


if __name__ == "__main__":
    main()
