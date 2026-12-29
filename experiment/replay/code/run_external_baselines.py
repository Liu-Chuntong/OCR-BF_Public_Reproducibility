"""Run the uncapped reference or the optional default-parameter benchmark."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import time

import numpy as np
import pandas as pd
from numba import njit
from openpyxl.styles import Alignment, Border, Font, Side
from openpyxl.utils import get_column_letter

import run_batch as rb
from independent_power import grid_power


OUT = rb.ROOT.parent / "artifacts" / "default_baselines"
BUDGETS = (350, 500, 650)
TARGETS = (.01, .02, .05)
CAPACITY = 980
SIGMA = 2.
CUT = int((rb.TEST-rb.EPOCH).total_seconds() // 20)
EASY = "EASY-Fixed15"
STRETCH = "KS-Stretch-2sigma"
UNCAPPED = "EASY-Uncapped"
OCR = "OCR-BF"


@njit(cache=True)
def gaussian_prefix(ids, order, mu, sigma, running_mean, running_var, cap, z):
    n = 0
    for k in order:
        j = ids[k]
        var = running_var + sigma[j]**2
        mean = running_mean + mu[j]
        if mean + z*np.sqrt(max(var, 0.)) > cap:
            break
        running_mean, running_var = mean, var
        n += 1
    return n


@njit(cache=True)
def stretch_schedule(arrivals, runtime, limits, nodes, mu, sigma, cap, capacity, z,
                     solo_log=None, window=0):
    """Port the artifact's capped branch; use queue order to resolve exact ties."""
    n = len(arrivals)
    assert window >= 0
    scan_limit = min(n, window) if window else n
    starts = np.full(n, -1.)
    ends = np.empty(n)
    nxt, prev = np.full(n, -1, np.int64), np.full(n, -1, np.int64)
    active = np.empty(capacity, np.int64)
    ids, score, weights = np.empty(scan_limit, np.int64), np.empty(scan_limit), mu+z*sigma
    head, tail, incoming, done = -1, -1, 0, 0
    count, used = 0, 0
    mean, var = 0., 0.
    while done < n:
        finish = np.inf
        for k in range(count):
            finish = min(finish, ends[active[k]])
        now = min(finish, arrivals[incoming] if incoming < n else np.inf)
        assert np.isfinite(now)
        k = 0
        while k < count:
            j = active[k]
            if ends[j] == now:
                used -= nodes[j]
                mean -= mu[j]
                var -= sigma[j]**2
                count -= 1
                active[k] = active[count]
                done += 1
            else:
                k += 1
        while incoming < n and arrivals[incoming] == now:
            j = incoming
            prev[j] = tail
            if tail < 0:
                head = j
            else:
                nxt[tail] = j
            tail = j
            incoming += 1
        room = capacity-used
        if head < 0 or room == 0:
            continue
        if count == 0:
            mean, var = 0., 0.
            if solo_log is not None and weights[head] > cap:
                # A job that fails even the singleton test can run only at an idle head.
                j = head
                head = nxt[j]
                if head < 0:
                    tail = -1
                else:
                    prev[head] = -1
                solo_log[j] = True
                starts[j], ends[j] = now, now+runtime[j]
                active[0] = j
                count, used, mean, var = 1, nodes[j], mu[j], sigma[j]**2
                continue
        if solo_log is not None and count == 1 and solo_log[active[0]]:
            continue
        eligible, best, best_score = 0, -1, -1.
        # Count queue positions before eligibility checks, as in the OCR-BF replay.
        j, visited = head, 0
        while j >= 0 and visited < scan_limit:
            visited += 1
            if nodes[j] <= room and (solo_log is None or weights[j] <= cap):
                rank = (now-arrivals[j]+limits[j])/limits[j]/weights[j]
                ids[eligible], score[eligible] = j, rank
                if rank > best_score:
                    best, best_score = j, rank
                eligible += 1
            j = nxt[j]
        if best < 0 or mean+mu[best]+z*np.sqrt(max(var+sigma[best]**2, 0.)) > cap:
            assert count > 0
            continue
        order = np.argsort(-score[:eligible], kind="mergesort")
        n_selected = gaussian_prefix(ids, order, mu, sigma, mean, var, cap, z)
        for k in order[:n_selected]:
            j = ids[k]
            if used+nodes[j] > capacity:
                continue
            p, q = prev[j], nxt[j]
            if p < 0:
                head = q
            else:
                nxt[p] = q
            if q < 0:
                tail = p
            else:
                prev[q] = p
            starts[j], ends[j] = now, now+runtime[j]
            active[count] = j
            count += 1
            used += nodes[j]
            mean += mu[j]
            var += sigma[j]**2
        assert used <= capacity and mean+z*np.sqrt(max(var, 0.)) <= cap+1.e-5
    return starts


def self_check():
    # Power scanning stops at the first rejection, even if a later job would fit.
    ids = np.arange(3)
    mu = np.array([4., 7., 1.])
    assert gaussian_prefix(ids, ids, mu, np.zeros(3), 0., 0., 10., 2.) == 1
    # Power picks all three; placement skips the second job and admits the third.
    start = stretch_schedule(np.zeros(3), np.array([4., 1., 1.]), np.ones(3),
                             np.array([2, 2, 1]), np.array([1., 2., 3.]), np.ones(3),
                             100., 3, 2.)
    np.testing.assert_array_equal(start, [0., 4., 0.])
    # Equal ranks use submission order; the first job alone exhausts the power allowance.
    start = stretch_schedule(np.zeros(2), np.ones(2), np.ones(2),
                             np.ones(2, np.int64), np.ones(2), np.ones(2), 3., 2, 2.)
    np.testing.assert_array_equal(start, [0., 1.])


def measure(jobs, a, st):
    audit = rb.independent_audit(st, jobs)
    power, occupied = grid_power(st, a[1], a[3], *a[7:10], 0)
    active = power[CUT:][occupied[CUT:] > 0]
    assert len(active) > 0 and np.isfinite(active).all()
    test = jobs.role.eq("test").to_numpy()
    wait = st[test]-a[0][test]
    runtime = a[1][test]
    out = dict(wait_h=wait.mean()/3600, slowdown=np.mean((wait+runtime)/np.maximum(runtime, 60.)),
               K=len(active), peak_grid_kw=active.max()/1000,
               test_jobs=int(test.sum()), jobs= len(st), peak_nodes=audit["peak_nodes_independent"])
    return out, active


def worker(task):
    name, budget = task
    t0 = time.perf_counter()
    jobs, a = rb.load()
    assert jobs.role.value_counts().to_dict() == {"test": 123541, "calibration": 42111}
    bound = np.inf if budget is None else budget*1000.
    stats = None
    if name == STRETCH:
        assert np.max(a[4]+SIGMA*a[5]) < bound and np.max(a[3]) <= CAPACITY
        st = stretch_schedule(*a[:6], bound, CAPACITY, SIGMA)
    else:
        uncapped = name == UNCAPPED
        if not uncapped:
            assert np.max(1.15*a[4]) < bound
        st, _, stats, _, diagnostics, _ = rb.simulate(
            *a, 0 if uncapped else 2, CAPACITY, bound, .05, 0., np.zeros((10, rb.N_BINS)),
            CUT*20., a[0][-1], 0)
        assert diagnostics[2] == 0
    row, active = measure(jobs, a, st)
    if stats is not None:
        np.testing.assert_array_equal(stats[1:, 8:10].sum(axis=0),
                                      [len(active), np.count_nonzero(active > bound)])
    if budget is not None:
        e = int(np.count_nonzero(active > bound))
        row.update(exceedances=e, risk=e/len(active))
    else:
        # Descriptive scoring only; this schedule never sees a cap.
        for b in BUDGETS:
            row[f"ex_post_risk_{b}"] = np.mean(active > 1000*b)
    schedule = OUT/"schedules"/f"{name}_{budget if budget else 'no_cap'}.parquet"
    pd.DataFrame({"source_row":jobs.source_row, "start_s":st}).to_parquet(schedule, index=False)
    print(name, budget, row, flush=True)
    return dict(method=name, budget_kw=budget, seconds=time.perf_counter()-t0, **row)


def ocr_reference(jobs, arrays):
    # Score the frozen manuscript schedule, rather than rerunning or retuning OCR-BF.
    rows = []
    for b in BUDGETS:
        for a in TARGETS:
            name = f"OCR-BF_B{b}_a{a:.2f}_phase.parquet"
            previous = pd.read_parquet(rb.RESULTS/"full/schedules"/name, columns=["source_row","start_s"])
            np.testing.assert_array_equal(jobs.source_row, previous.source_row)
            row, active = measure(jobs, arrays, previous.start_s.to_numpy())
            n = int(np.count_nonzero(active > b*1000))
            rows.append(dict(method=OCR, budget_kw=b, alpha=a, exceedances=n, risk=n/len(active), **row))
    return pd.DataFrame(rows)


def publish(new, ocr):
    match, cells = [], []
    for b in BUDGETS:
        for alpha in TARGETS:
            proposed = ocr.loc[(ocr.budget_kw == b) & (ocr.alpha == alpha)].iloc[0].to_dict()
            group = [proposed]
            for name in (EASY, STRETCH):
                group.append(new.loc[(new.method == name) & (new.budget_kw == b)].iloc[0].to_dict())
            for row in group:
                row["alpha"] = alpha
                row["feasible"] = row["risk"] <= alpha
                cells.append(row)
            for row in group[1:]:
                match.append(dict(budget_kw=b, alpha=alpha, method=row["method"],
                                  baseline_risk=row["risk"], baseline_feasible=row["feasible"],
                                  ocr_risk=proposed["risk"], ocr_feasible=proposed["feasible"],
                                  ocr_wait_reduction_pct=100*(1-proposed["wait_h"]/row["wait_h"]),
                                  ocr_slowdown_reduction_pct=100*(1-proposed["slowdown"]/row["slowdown"]),
                                  ranked=bool(row["feasible"] and proposed["feasible"])))
    raw = pd.DataFrame(cells).drop(columns="seconds", errors="ignore")
    match = pd.DataFrame(match)
    uncapped = new[new.method == UNCAPPED].dropna(axis=1, how="all")
    raw.to_csv(OUT/"table1_long.csv", index=False, encoding="utf-8-sig")
    match.to_csv(OUT/"matched_comparison.csv", index=False, encoding="utf-8-sig")
    uncapped.to_csv(OUT/"uncapped_reference.csv", index=False, encoding="utf-8-sig")
    new.to_csv(OUT/"replays.csv", index=False, encoding="utf-8-sig")
    notes = pd.DataFrame([
        ("Scope", "Preliminary defaults; no tuning. Original phase reconstruction and 20-s active post-dispatch risk grid."),
        ("Data", "42,111 calibration and 123,541 test jobs; complete queue drain. Wait and bounded slowdown use the test-job cohort."),
        ("EASY-Fixed15", "FCFS queue-head reservation, first 64 queue entries, submitted time limits, and 1.15 times the summed predicted mean job power."),
        ("KS-Stretch-2sigma", "PM100 port of the published Knapsack Stretch artifact's capped branch; full eligible queue, submitted wall times, and fixed z=2."),
        ("KS source", "Artifact DOI 10.5281/zenodo.13961003, easy-powercap commit 1d7b8b0346fe21fdfa866cb76adcb839b3d51a7a."),
        ("KS adaptation", "PM100 job-power predictions and node capacity replace original input and platform; cap remains active; idle power excluded. Stable queue-order ties."),
        ("Risk comparison", "Both capped references ignore alpha in dispatch, so the same physical replay at each budget is scored against 1%, 2%, and 5%. Dagger marks exceedance above target."),
        ("Uncapped", "Same node-only EASY and first-64 window, without the power check. Ex-post risks at the three thresholds are descriptive, outside risk rankings."),
        ("OCR-BF", "The nine archived primary schedules were rescored independently on the same grid, with no change to the original policy."),
    ], columns=["Topic","Definition"])
    path = OUT/"OCR-BF_D3_default_baselines.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, sheet in [("Notes", notes), ("Full metrics", raw), ("Pairwise", match), ("Uncapped", uncapped)]:
            sheet.to_excel(writer, sheet_name=name, index=False)
            ws = writer.sheets[name]
            ws.freeze_panes = "C2"
            ws.auto_filter.ref = ws.dimensions
            ws.sheet_view.showGridLines = False
            for j, field in enumerate(sheet.columns, 1):
                ws.column_dimensions[get_column_letter(j)].width = 110 if field == "Definition" else max(17,len(field)+3)
                for c in next(ws.iter_cols(min_col=j,max_col=j)):
                    c.font = Font(name="Times New Roman",bold=c.row == 1)
                    if c.row > 1 and (field in {"alpha","risk","baseline_risk","ocr_risk"} or field.startswith("ex_post_risk")):
                        c.number_format = "0.0000%"
        ws = writer.book.create_sheet("Table 1", index=0)
        ws.sheet_view.showGridLines = False
        ws.freeze_panes = "C4"
        ws.merge_cells("A1:K1")
        ws["A1"] = "Default external baselines and OCR-BF on the primary PM100 replay"
        ws["A2"], ws["B2"] = "Budget (kW)", "Policy"
        for i, alpha in enumerate(TARGETS):
            col = 3+3*i
            ws.merge_cells(start_row=2,end_row=2,start_column=col,end_column=col+2)
            ws.cell(2,col,f"Risk target {alpha:.0%}")
            for k, label in enumerate(["Mean wait (h)", "Bounded slowdown", "Observed risk"]):
                ws.cell(3,col+k,label)
        for i, b in enumerate(BUDGETS):
            for k, name in enumerate((OCR, EASY, STRETCH)):
                rr = 4+3*i+k
                if k == 0:
                    ws.cell(rr,1,b)
                    ws.merge_cells(start_row=rr,end_row=rr+2,start_column=1,end_column=1)
                ws.cell(rr,2,name)
                for j, alpha in enumerate(TARGETS):
                    g = raw.loc[(raw.budget_kw == b) & (raw.alpha == alpha)]
                    rec = g[g.method == name].iloc[0]
                    eligible = g[g.feasible]
                    for l, metric in enumerate(["wait_h","slowdown","risk"]):
                        c = ws.cell(rr,3+3*j+l,rec[metric])
                        c.font = Font(name="Times New Roman",bold=bool(rec.feasible and rec[metric] == eligible[metric].min()))
                        c.number_format = ("0.0000%" if rec.feasible else '0.0000%" †"') if l == 2 else ("#,##0.00" if l == 0 else "#,##0.0")
        ws.append(["Uncapped EASY is reported separately. Bold values are minima among risk-feasible policies; † indicates risk above target."])
        ws.merge_cells("A13:K13")
        for row in ws.iter_rows(min_row=1, max_row=13):
            for c in row:
                c.alignment = Alignment(horizontal="center" if c.row != 13 else "left", vertical="center")
                if c.row < 4 or c.column <= 2 or c.row == 13:
                    c.font = Font(name="Times New Roman",bold=c.row<4 or c.value==OCR)
                if c.row in (3,6,9,12):
                    c.border = Border(bottom=Side(style="thin",color="000000"))
        for col in range(1,12):
            ws.column_dimensions[get_column_letter(col)].width = 20 if col!=1 else 14
        writer.book.active = 0
    print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--uncapped-only", action="store_true")
    args = parser.parse_args()
    self_check()
    (OUT/"schedules").mkdir(parents=True, exist_ok=True)
    if args.uncapped_only:
        pd.DataFrame([worker((UNCAPPED, None))]).dropna(axis=1, how="all").to_csv(
            OUT / "uncapped_reference.csv", index=False
        )
        return
    design = dict(fixed_easy_margin=.15, gaussian_sigma=SIGMA, reference_capacity=CAPACITY,
                  easy_candidate_window=64, knapsack_window="full queue, initial node prefilter",
                  trace_mode="phase", policies_tuned=False,
                  artifact="10.5281/zenodo.13961003",
                  scheduler_commit="1d7b8b0346fe21fdfa866cb76adcb839b3d51a7a")
    (OUT/"design.json").write_text(json.dumps(design, indent=2)+"\n", encoding="utf8")
    tasks = [(name, b) for b in BUDGETS for name in (EASY, STRETCH)]+[(UNCAPPED,None)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(worker, tasks))
    assert len(rows) == 7
    jobs, arrays = rb.load()
    publish(pd.DataFrame(rows), ocr_reference(jobs, arrays))


if __name__ == "__main__":
    main()
