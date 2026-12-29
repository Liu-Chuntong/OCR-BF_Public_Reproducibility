"""Paired PM100 stress replays with test-only changes to job power traces."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from numba import njit
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

import run_batch as rb
from d10_new_baselines import schedule
from independent_power import grid_power


OUT = rb.ROOT.parent / "artifacts" / "Q2e_power_stress"
STEP = 20
CUT = int((rb.TEST - rb.EPOCH).total_seconds() / STEP)
SEEDS = (20262501, 20262502, 20262503, 20262504, 20262505)
ADAPTIVE = {
    "OCR-BF": "OCR-BF",
    "DPB-BF": "DPB-BF",
    "MIR-BF": "MIR-BF",
    "GLOBAL-RC20": "GLOBAL-RC20",
    "SCAR-RC20": "SCAR-RC20",
    "OCR-NOINNOV": "OCR-NOINNOV",
}
BASELINES = ("DPB-BF", "MIR-BF", "GLOBAL-RC20", "SCAR-RC20", "KS-Stretch", "EASY-Fixed")
CASES = {
    "Clean": (0, 1.0), "Vol1.5": (1, 1.5), "Vol2": (1, 2.0),
    "AR0": (2, 0.0), "AR0.6": (2, 0.6), "AR0.9": (2, 0.9),
    "Up1.5": (3, 1.5), "Up2": (3, 2.0),
    "Down1.5": (4, 1.5), "Down2": (4, 2.0),
}
KEY = ["scenario", "seed", "budget_kw", "target_pct"]


@njit(cache=True)
def rms_delta(x):
    mean_sq = 0.0
    for i in range(1, len(x)):
        mean_sq += (float(x[i]) - float(x[i - 1])) ** 2
    return np.sqrt(mean_sq / max(len(x) - 1, 1))


@njit(cache=True)
def acf_one(x):
    d = x.astype(np.float64) - np.mean(x)
    var = np.dot(d, d)
    return np.dot(d[1:], d[:-1]) / var if var > 1e-12 else np.nan


@njit(cache=True)
def amplify(x, factor):
    mean = np.mean(x)
    shifted = mean + factor * (x.astype(np.float64) - mean)
    constrained = np.any(shifted < 0)
    np.maximum(shifted, 0, shifted)
    if constrained and mean > 0:
        shifted *= mean / np.mean(shifted)
    return shifted, constrained


@njit(cache=True)
def change_plant(src, offsets, lengths, test_ids, kind, value, seed):
    np.random.seed(seed)
    dst = src.copy()
    # Eligible, changed, nonnegativity repair, level SD ratio, increment RMS
    # ratio, pre/post ACF, amplified-segment RMS ratio, relative mean drift.
    audit = np.full((len(test_ids), 9), np.nan)
    audit[:, :3] = 0
    for i, j in enumerate(test_ids):
        n = lengths[j]
        min_n = 8 if kind == 1 else 32
        if n < min_n:
            continue
        off = offsets[j]
        x = src[off:off+n]
        sd = np.std(x.astype(np.float64))
        if sd <= 1e-9:
            continue
        audit[i, 0] = 1
        if kind == 1:
            new, repair = amplify(x, value)
        elif kind == 2:
            z = np.random.standard_normal(n)
            for k in range(1, n):
                z[k] = value * z[k - 1] + np.sqrt(1 - value * value) * z[k]
            new = np.empty(n)
            new[np.argsort(z)] = np.sort(x).astype(np.float64)
            repair = False
        else:
            left, right = (n // 2, n) if kind == 3 else (0, n // 2)
            new = x.astype(np.float64)
            segment, repair = amplify(x[left:right], value)
            new[left:right] = segment
            local = rms_delta(x[left:right])
            if local > 0:
                audit[i, 7] = rms_delta(segment) / local
        dst[off:off+n] = new
        y = dst[off:off+n]
        audit[i, 1] = np.any(x != y)
        audit[i, 2] = repair
        audit[i, 3] = np.std(y.astype(np.float64)) / sd
        audit[i, 4] = rms_delta(y) / rms_delta(x)
        if kind == 2:
            audit[i, 5] = acf_one(x)
            audit[i, 6] = acf_one(y)
        audit[i, 8] = abs(np.mean(y.astype(np.float64)) - np.mean(x.astype(np.float64))) / max(1, np.mean(x.astype(np.float64)))
    return dst, audit


@njit(cache=True)
def fixed_schedule_scale(starts, runtime, sigma, offsets, lengths, clean, stress, ids, changed):
    # One row per audited job; align the actual pre-dispatch 20-s readings.
    # At the switch and 5/15/30 readings later, evaluate q and the next
    # 10-increment RMS, which is used only as an offline reference.
    out = np.full((len(ids), 13), np.nan)
    for i, j in enumerate(ids):
        if not changed[i]:
            continue
        st, dur, off, n = starts[j], runtime[j], offsets[j], lengths[j]
        first = int(np.floor(st / STEP)) + 1
        last = int(np.ceil((st + dur) / STEP))
        nobs = last - first
        if nobs < 20:
            continue
        splits = n // 2
        centre = -1
        extra = (0, 5, 15, 30)
        scale = max(sigma[j], 1.0)
        prefix = np.zeros(nobs)
        prefix0 = np.zeros(nobs)
        previous = previous0 = 0.0
        for k in range(nobs):
            pos = min(n - 1, int(((first + k) * STEP - st) / dur * n))
            if pos >= splits and centre == -1:
                centre = k
            p, p0 = stress[off + pos], clean[off + pos]
            if k:
                prefix[k] = prefix[k-1] + ((p - previous) / scale)**2
                prefix0[k] = prefix0[k-1] + ((p0 - previous0) / scale)**2
            previous, previous0 = p, p0
        out[i, 0] = np.sqrt((1 + prefix[-1]) / (1 + prefix0[-1]))
        if centre < 5:
            continue
        for h, add in enumerate(extra):
            k = centre - 1 if h == 0 else centre + add - 1
            if k + 10 < nobs:
                out[i, 1+3*h] = np.sqrt((1 + prefix[k]) / (1 + k))
                out[i, 2+3*h] = np.sqrt((1 + prefix0[k]) / (1 + k))
                out[i, 3+3*h] = np.sqrt((prefix[k+10] - prefix[k]) / 10)
    return out


def self_check():
    clean = np.array([9, 9, 9, 9, 11, 11, 11, 11] * 4, np.float32)
    ids, offset, length = np.array([0]), np.array([0]), np.array([len(clean)])
    twice, _ = change_plant(clean, offset, length, ids, 1, 2., 12)
    np.testing.assert_allclose(twice.mean(), clean.mean())
    np.testing.assert_allclose(rms_delta(twice), 2 * rms_delta(clean))
    corr, _ = change_plant(clean, offset, length, ids, 2, .9, 12)
    np.testing.assert_array_equal(np.sort(corr), np.sort(clean))
    up, _ = change_plant(clean, offset, length, ids, 3, 2., 12)
    np.testing.assert_array_equal(up[:16], clean[:16])
    assert rms_delta(up[16:]) == 2 * rms_delta(clean[16:])
    assert np.min(up) >= 0 and up.mean() == clean.mean()


def checked_archive(jobs, path):
    ref = pd.read_parquet(path, columns=["source_row", "start_s"])
    np.testing.assert_array_equal(ref.source_row.to_numpy(), jobs.source_row.to_numpy())
    return ref.start_s.to_numpy(float)


def score(jobs, arrays, starts, budget, alpha, result=None):
    audit = rb.independent_audit(starts, jobs)
    total, used = grid_power(starts, arrays[1], arrays[3], *arrays[7:], 0)
    active = used[CUT:] > 0
    exceed = active & (total[CUT:] > budget * 1000)
    k, e = int(active.sum()), int(exceed.sum())
    if result is not None:
        np.testing.assert_array_equal([k, e], result[2][1:, 8:10].sum(axis=0))
    edges = np.flatnonzero(np.diff(np.r_[False, exceed, False]))
    runs = edges[1::2] - edges[::2]
    test = jobs.role.eq("test").to_numpy()
    wait, runtime = (starts - arrays[0])[test], arrays[1][test]
    return {
        "test_jobs": int(test.sum()), "K": k, "exceeding": e,
        "risk_pct": 100 * e / k, "feasible": e / k <= alpha,
        "wait_h": wait.mean() / 3600.,
        "slowdown": np.mean((wait + runtime) / np.maximum(runtime, 60)),
        "episode_p95_min": np.quantile(runs, .95) * STEP / 60 if len(runs) else 0.,
        "max_episode_min": (runs.max() if len(runs) else 0) * STEP / 60,
        "max_excess_kw": max(0., total[CUT:][active].max() / 1000 - budget),
        "peak_nodes": audit["peak_nodes_independent"],
    }


def summarize(df):
    clean = df[df.scenario.eq("Clean")].set_index(["budget_kw", "target_pct", "method"])
    merged = df.join(clean[["risk_pct", "wait_h"]].add_prefix("clean_"),
                     on=["budget_kw", "target_pct", "method"])
    merged["risk_delta_pp"] = merged.risk_pct - merged.clean_risk_pct
    merged["wait_change_pct"] = 100 * (merged.wait_h / merged.clean_wait_h - 1)
    pairs = []
    for key, group in merged.groupby(KEY, sort=False):
        rec = dict(zip(KEY, key))
        proposed = group[group.method.eq("OCR-BF")].iloc[0]
        noinnov = group[group.method.eq("OCR-NOINNOV")].iloc[0]
        feas = group[group.method.isin(BASELINES) & group.feasible]
        rec.update(ocr_feasible=proposed.feasible, noinnov_feasible=noinnov.feasible,
                   both_feasible=bool(proposed.feasible and noinnov.feasible),
                   wait_gain_vs_noinnov_pct=100 * (1 - proposed.wait_h / noinnov.wait_h),
                   feasible_baselines=len(feas))
        for metric in ("wait_h", "slowdown", "episode_p95_min"):
            if len(feas) == 0:
                continue
            ref = feas.loc[feas[metric].idxmin()]
            rec[f"best_{metric}"] = ref.method
            rec[f"win_{metric}"] = bool(proposed.feasible and proposed[metric] < ref[metric])
            rec[f"gain_{metric}_pct"] = 100 * (1 - proposed[metric] / ref[metric]) if ref[metric] else np.nan
        pairs.append(rec)
    pairs = pd.DataFrame(pairs)
    agg = merged.groupby(["scenario", "budget_kw", "target_pct", "method"], sort=False).agg(
        runs=("seed", "size"), feasible_runs=("feasible", "sum"),
        risk_mean_pct=("risk_pct", "mean"), risk_min_pct=("risk_pct", "min"),
        risk_max_pct=("risk_pct", "max"), mean_wait_h=("wait_h", "mean"),
        mean_slowdown=("slowdown", "mean"), mean_episode_p95_min=("episode_p95_min", "mean"),
        mean_wait_change_pct=("wait_change_pct", "mean"),
    ).reset_index()
    return merged, pairs, agg


def export(folder, raw, audit, response, cfg):
    df, pairs, agg = summarize(pd.DataFrame(raw))
    audit, response = pd.DataFrame(audit), pd.DataFrame(response)
    tables = {"Summary": agg, "Comparisons": pairs, "Run detail": df,
              "Trace audit": audit, "Scale response": response, "Settings": pd.DataFrame(cfg)}
    with pd.ExcelWriter(folder / "OCR-BF_power_stress.xlsx", engine="openpyxl") as wb:
        for name, data in tables.items():
            data.to_excel(wb, sheet_name=name, index=False)
            ws = wb.sheets[name]
            ws.freeze_panes = "B2"
            ws.auto_filter.ref = ws.dimensions
            for col in ws.iter_cols():
                for cell in col:
                    cell.font = Font(name="Times New Roman", size=11, bold=cell.row == 1,
                                     color="FFFFFF" if cell.row == 1 else "162336")
                    if cell.row == 1:
                        cell.fill = PatternFill("solid", fgColor="254963")
                        cell.alignment = Alignment(wrap_text=True)
                    elif cell.data_type == "n":
                        cell.number_format = "0.0000" if isinstance(cell.value, float) else "0"
                ws.column_dimensions[get_column_letter(col[0].column)].width = min(48, max(15, len(str(col[0].value))+4))
            ws.row_dimensions[1].height = 31
    df.to_csv(folder / "results.csv", index=False)
    pairs.to_csv(folder / "paired_comparisons.csv", index=False)
    agg.to_csv(folder / "summary.csv", index=False)
    audit.to_csv(folder / "trace_audit.csv", index=False)
    response.to_csv(folder / "scale_response.csv", index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--budgets", nargs="+", type=int, choices=(350, 500, 650), default=[350, 500, 650])
    p.add_argument("--targets", nargs="+", type=int, choices=(1, 2, 5), default=[2])
    p.add_argument("--scenarios", nargs="+", choices=tuple(CASES), default=list(CASES))
    p.add_argument("--seeds", type=int, choices=range(1, 6), default=5)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    state = out / "checkpoint.json"
    manifest = {"budgets_kw": sorted(set(args.budgets)), "targets_pct": sorted(set(args.targets)),
                "scenarios": ["Clean", *dict.fromkeys(s for s in args.scenarios if s != "Clean")],
                "correlation_seeds": list(SEEDS[:args.seeds]),
                "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    jobs, a = rb.load()
    assert jobs.role.value_counts().to_dict() == {"test": 123541, "calibration": 42111}
    ids = np.flatnonzero(jobs.role.eq("test").to_numpy())
    clean = a[-1]
    assert np.min(clean) >= 0 and np.isfinite(clean).all()
    self_check()
    raw, audits, response = [], [], []
    if state.exists():
        snapshot = json.loads(state.read_text(encoding="utf-8"))
        if snapshot["manifest"] != manifest:
            raise ValueError("Checkpoint configuration differs; select a separate --out directory.")
        raw, audits, response = (snapshot[k] for k in ("raw", "audits", "response"))
    done = {(row["scenario"], row["seed"], row["budget_kw"], row["target_pct"], row["method"]) for row in raw}
    cfg = []
    static = {}
    clean_ocr = {}
    free = checked_archive(jobs, rb.ROOT.parent / "artifacts" /
                           "default_baselines" / "schedules/EASY-Uncapped_no_cap.parquet")
    for b in manifest["budgets_kw"]:
        for t in manifest["targets_pct"]:
            static[b, t] = {"EASY-Uncapped": free}
            for method in ("KS-Stretch", "EASY-Fixed"):
                starts, field, value = schedule(method, b, t / 100., jobs)
                static[b, t][method] = starts
                cfg.append({"budget_kw": b, "target_pct": t, "method": method, "setting": field, "value": value})
            tag = f"OCR-BF_B{b}_a{t/100.:.2f}_phase.parquet"
            clean_ocr[b, t] = checked_archive(jobs, rb.RESULTS / "full/schedules" / tag)
    for source in ("frozen_config.json", "strong_frozen_config.json"):
        cfg.append({"method": "Adaptive policies", "setting": source,
                    "value": json.dumps(json.loads((rb.OLD / source).read_text(encoding="utf-8")), ensure_ascii=True)})
    for scenario in manifest["scenarios"]:
        kind, value = CASES[scenario]
        for seed in manifest["correlation_seeds"] if kind == 2 else (0,):
            t0 = time.perf_counter()
            methods = (*ADAPTIVE, "KS-Stretch", "EASY-Fixed", "EASY-Uncapped")
            cells = [(b, t) for b in manifest["budgets_kw"] for t in manifest["targets_pct"]]
            if all((scenario, seed, b, t, m) in done for b, t in cells for m in methods):
                continue
            plant = clean
            if kind:
                plant, diag = change_plant(clean, a[7], a[8], ids, kind, value, seed)
                eligible, changed = diag[:, 0] == 1, diag[:, 1] == 1
                assert eligible.any() and np.min(plant) >= 0 and np.isfinite(plant).all()
                row = dict(scenario=scenario, seed=seed, tested_jobs=len(ids), eligible=int(eligible.sum()),
                           modified=int(changed.sum()), nonnegativity_repairs=int(diag[:, 2].sum()),
                           largest_relative_mean_drift=float(np.nanmax(diag[:, 8])))
                for c, name in enumerate(("sd_ratio", "increment_rms_ratio", "acf_original", "acf_realized", "segment_rms_ratio"), 3):
                    if np.isfinite(diag[:, c]).any():
                        row[name] = float(np.nanmedian(diag[:, c]))
                audits.append(row)
                print("TRACE", row, flush=True)
                for b in manifest["budgets_kw"]:
                    # Deterministic stratified-in-order subsample, independent of power outcomes.
                    sample = np.arange(0, len(ids), 8)
                    target = 2 if 2 in manifest["targets_pct"] else manifest["targets_pct"][0]
                    q = fixed_schedule_scale(clean_ocr[b, target], a[1], a[5], a[7], a[8],
                                             clean, plant, ids[sample], changed[sample])
                    for h, location in enumerate(("before", "after_5", "after_15", "after_30")):
                        est, ref_clean, future = q[:, 1+3*h:4+3*h].T
                        good = np.isfinite(est) & np.isfinite(future)
                        if good.any():
                            response.append(dict(scenario=scenario, seed=seed, budget_kw=b, target_pct=target,
                                                 point=location, jobs=int(good.sum()),
                                                 median_q=float(np.median(est[good])),
                                                 median_q_vs_clean=float(np.median(est[good]/ref_clean[good])),
                                                 median_next10_rms=float(np.median(future[good])),
                                                 median_abs_rms_error=float(np.median(np.abs(est[good]-future[good]))),
                                                 median_unit_abs_rms_error=float(np.median(np.abs(1-future[good]))),
                                                 median_final_q_ratio=float(np.nanmedian(q[:, 0]))))
            arrays = [*a[:-1], plant]
            for b, t in cells:
                for method in methods:
                    if (scenario, seed, b, t, method) in done:
                        continue
                    alpha = t / 100.
                    result = None
                    if method in ADAPTIVE:
                        result, _ = rb.invoke(ADAPTIVE[method], jobs, arrays, b, alpha, 0, 256)
                        starts = result[0]
                        if scenario == "Clean" and method == "OCR-BF":
                            np.testing.assert_array_equal(starts, clean_ocr[b, t])
                    else:
                        starts = static[b, t][method]
                    raw.append(dict(scenario=scenario, seed=seed, budget_kw=b, target_pct=t,
                                    method=method, **score(jobs, arrays, starts, b, alpha, result)))
                    del starts, result
                print("CELL", scenario, seed, b, t, "elapsed", round(time.perf_counter()-t0, 1), flush=True)
            tmp = state.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(manifest=manifest, raw=raw, audits=audits, response=response),
                                      allow_nan=False), encoding="utf-8")
            tmp.replace(state)
            del plant, arrays
            gc.collect()
    export(out, raw, audits, response, cfg)
    print("DONE", len(raw), "policy-cell rows", out, flush=True)


if __name__ == "__main__":
    main()
