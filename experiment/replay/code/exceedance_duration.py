"""Integrate the reconstructed step traces, including changes between monitoring ticks."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import numpy as np
import pandas as pd
from numba import njit

from replay_exceedance import CUT, RUNS, KEY, STEP, rb, tag, MODES


@njit(cache=True)
def integer_grid(starts, runtime, offsets, lengths, samples, fixed, size):
    total = np.zeros(size)
    for j in range(len(starts)):
        s, d = int(starts[j]), int(runtime[j])
        assert starts[j] == s and runtime[j] == d and d > 0
        for t in range((s + STEP - 1)//STEP, (s + d + STEP - 1)//STEP):
            elapsed = t * STEP - s
            i = elapsed // STEP if fixed else elapsed * lengths[j] // d
            total[t] += samples[offsets[j] + min(i, lengths[j]-1)]
    return total


@njit(cache=True)
def integrate(starts, runtime, offsets, lengths, samples, fixed, cap, cut, grid_size):
    """Bucket power changes by 20 s interval, sorting only possible exceedance intervals."""
    n = len(starts)
    first = np.full(grid_size, -1, np.int64)
    links = np.empty(n, np.int64)
    pos = np.zeros(n, np.int64)
    when = starts.copy()
    for j in range(n):
        t = int(starts[j] // STEP)
        links[j] = first[t]
        first[t] = j
    times = np.empty(n)
    deltas = np.empty(n)
    power, duration, peak, excess_ws = 0., 0., 0., 0.
    grid = np.zeros(grid_size)
    for tick in range(grid_size):
        begin = tick * STEP
        end = begin + STEP
        j = first[tick]
        m = 0
        interior_delta = positive_delta = 0.
        while j != -1:
            nxt = links[j]
            k = pos[j]
            length = lengths[j]
            off = offsets[j]
            at = when[j]
            while at < end:
                # End-of-job event removes the sample held just before completion.
                if k == length:
                    last = min(length - 1, int(np.ceil(runtime[j] / STEP)) - 1) if fixed else k - 1
                    delta = -np.float64(samples[off + last])
                else:
                    delta = np.float64(samples[off+k])
                    if k:
                        delta -= samples[off+k-1]
                if at == begin:
                    power += delta
                elif delta != 0.:
                    if m >= len(times):
                        raise ValueError("Too many simultaneous power changes")
                    times[m] = at
                    deltas[m] = delta
                    interior_delta += delta
                    positive_delta += max(0., delta)
                    m += 1
                if k == length:
                    break
                k += 1
                if k == length or (fixed and k * STEP >= runtime[j]):
                    k = length
                    at = starts[j] + runtime[j]
                else:
                    at = starts[j] + (k * STEP if fixed else k * runtime[j] / length)
            if at >= end:
                dest = int(at // STEP)
                if dest >= grid_size:
                    raise ValueError("Power change after replay end")
                links[j] = first[dest]
                first[dest] = j
                when[j], pos[j] = at, k
            j = nxt
        grid[tick] = power
        if tick < cut or power + positive_delta <= cap:
            power += interior_delta
            continue
        # Equal timestamps have zero intervening duration and cannot create a peak.
        prev = float(begin)
        for ix in np.argsort(times[:m]):
            dt = times[ix] - prev
            if dt > 0 and power > cap:
                duration += dt
                excess_ws += (power - cap) * dt
                peak = max(peak, power - cap)
            prev = times[ix]
            power += deltas[ix]
        if power > cap:
            duration += end - prev
            excess_ws += (power - cap) * (end - prev)
            peak = max(peak, power - cap)
    assert abs(power) < 1.e-6
    return duration, peak, excess_ws, grid


def check_integrator():
    # Uneven sample windows, simultaneous start/end, short job, truncation and tail hold.
    starts = np.array([0., 19., 31., 40.])
    runtime = np.array([31., 9., 9., 45.])
    lengths = np.array([2, 2, 1, 2])
    offsets = np.array([0, 2, 4, 5])
    values = np.array([110., 30., 100., 50., 70., 90., 120.], dtype=np.float32)
    for fixed in [False, True]:
        for cut in [0, 1, 3]:
            for cap in (50., 100., 110., 180., 500.):
                duration, peak, area, grid = integrate(
                    starts, runtime, offsets, lengths, values, fixed, cap, cut, 7)
                t = np.arange(0., 140., .5)
                total = np.zeros(len(t))
                for s, d, off, size in zip(starts, runtime, offsets, lengths):
                    active = (t >= s) & (t < s + d)
                    ix = np.floor((t[active] - s) / (20. if fixed else d/size)).astype(int)
                    total[active] += values[off + np.minimum(ix, size-1)]
                np.testing.assert_array_equal(total[::40], grid)
                e = np.maximum(total[t >= cut*20] - cap, 0)
                np.testing.assert_allclose([duration, peak, area],
                                           [.5*np.count_nonzero(e), e.max(), .5*e.sum()])


def worker(method):
    _, arrays = rb.load()
    records = []
    for r in pd.read_csv(RUNS / f"{method}.csv").itertuples():
        cell = tag(r.budget_kw, r.alpha, r.reconstruction)
        with np.load(RUNS / f"{method}_{cell}.npz") as run:
            starts, grid = run["starts"], run["grid_w"]
        seconds, peak, area, sweep = integrate(
            starts, arrays[1], *arrays[7:10], r.reconstruction == MODES[1],
            1000. * r.budget_kw, CUT, len(grid))
        exact = integer_grid(starts, arrays[1], *arrays[7:10], r.reconstruction == MODES[1], len(grid))
        np.testing.assert_array_equal(exact, sweep)
        exceed = np.count_nonzero(exact[CUT:] > 1000*r.budget_kw)
        # The simulator indexes a sample with floor(elapsed/runtime*length).
        # At exact boundaries this can round down by one in floating point.
        diff = np.count_nonzero(grid[CUT:] != sweep[CUT:])
        flips = np.count_nonzero((grid[CUT:] > 1000*r.budget_kw) !=
                                 (sweep[CUT:] > 1000*r.budget_kw))
        records.append({**{k: getattr(r, k) for k in KEY},
                        "trace_seconds":seconds, "trace_hours":seconds/3600,
                        "trace_max_kw":peak/1000, "trace_max_pct":peak/(10*r.budget_kw),
                        "trace_excess_kWh":area/3.6e6,
                        "integer_grid_exceedances":exceed, "integer_feasible":exceed/r.K <= r.alpha,
                        "boundary_rounding_diffs":diff, "boundary_indicator_flips":flips})
        print(method, cell, "hours", round(seconds/3600, 3), "rounding", diff, flips, flush=True)
    pd.DataFrame(records).to_csv(RUNS / f"duration_{method}.csv", index=False)
    return len(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    check_integrator()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(worker, "OCR-BF" if m == "OCR-BF" else m) for m in rb.METHODS]
        assert sum(f.result() for f in as_completed(futures)) == 90
