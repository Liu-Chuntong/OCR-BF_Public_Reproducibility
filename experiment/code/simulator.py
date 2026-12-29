"""Compiled nonpreemptive simulator. Future traces are confined to the plant."""
import numpy as np
from numba import njit

WINDOW = 64
N_BINS = 240
RESIDUAL_MIN = -20.
BIN_WIDTH = .25
PRIOR_MASS = 64.
DECAY = 2. ** (-300. / 86400.)


@njit(cache=True)
def context(used, low, capacity):
    load = used / capacity
    low_fraction = low / max(used, 1)
    a = 0 if load < .4 else (1 if load < .7 else 2)
    b = 0 if low_fraction < 1 / 3 else (1 if low_fraction < 2 / 3 else 2)
    return 1 + a * 3 + b


@njit(cache=True)
def histogram_quantiles(hist, alpha):
    quantiles = np.zeros(10)
    global_mass = np.sum(hist[0])
    for c in range(10):
        mass = np.sum(hist[c])
        if c > 0:
            mass += PRIOR_MASS
        target = (1 - alpha) * mass
        cumulative = 0.
        for k in range(N_BINS):
            value = hist[c, k]
            if c > 0:
                value += PRIOR_MASS * hist[0, k] / max(global_mass, 1.e-9)
            cumulative += value
            if cumulative >= target:
                quantiles[c] = RESIDUAL_MIN + (k + 1) * BIN_WIDTH
                break
    return quantiles


@njit(cache=True)
def upper_bound(mode, mean, variance, used, low, capacity, cap, z, quantiles):
    if mode == 0:
        return 0.
    if mode == 1:
        return mean
    if mode == 2:
        return 1.15 * mean
    q = z if mode == 3 else quantiles[0]
    if mode >= 5:
        q = quantiles[context(used, low, capacity)]
    return max(.25 * mean, mean + q * np.sqrt(max(variance, 0.)))


@njit(cache=True)
def actual_power(active, count, starts, now, runtime, offsets, lengths, power, replay_mode):
    total = 0.
    for k in range(count):
        j = active[k]
        elapsed = now - starts[j]
        if replay_mode == 0:
            position = int(elapsed / runtime[j] * lengths[j])
        else:
            position = int(elapsed / 20.)
        position = min(max(position, 0), lengths[j] - 1)
        total += power[offsets[j] + position]
    return total


@njit(cache=True)
def simulate(arrival, runtime, limit, nodes, mu, sigma, low_flag, offsets, lengths,
             power, mode, capacity, cap, alpha, z, initial_hist, test_boundary,
             final_arrival, replay_mode=0, aging=True, risk_target=-1.,
             feedback_s=300., alpha_gain=.002, priority_mode=0, rank_runtime=None,
             forced_bounds=None, record_trace=True):
    n = len(arrival)
    starts = np.full(n, -1., dtype=np.float64)
    nxt = np.full(n, -1, dtype=np.int64)
    prev = np.full(n, -1, dtype=np.int64)
    active = np.empty(capacity + 8, dtype=np.int64)
    finishes = np.zeros(n, dtype=np.float64)
    planned = np.zeros(n, dtype=np.float64)
    candidates = np.empty(WINDOW, dtype=np.int64)
    ranks = np.empty(WINDOW, dtype=np.float64)
    releases = np.empty(capacity + 8, dtype=np.float64)
    order_buffer = np.empty(capacity + 8, dtype=np.int64)
    queue_head, queue_tail = -1, -1
    active_count, next_arrival, completed, queue_count = 0, 0, 0, 0
    used, low_nodes, sum_mu, sum_var = 0, 0, 0., 0.
    hist = initial_hist.copy()
    quantiles = histogram_quantiles(hist, alpha)
    max_ticks = int((arrival[-1] + np.sum(runtime * nodes) / capacity + np.max(runtime) + 86400 * 30) / 20) + 10
    # Output telemetry is sampled every minute; risk integrates all events and
    # 20-second telemetry, including jobs shorter than the sampling interval.
    trace = np.empty(((max_ticks // 3 + 100) if record_trace else 0, 14), dtype=np.float64)
    trace_count = 0
    # rows: July, test arrival window, post-arrival tail
    # columns: elapsed, active, exceeded, excess area, coverage fail,
    # node area, energy, peak, monitor n, monitor exceeded
    statistics = np.zeros((3, 10), dtype=np.float64)
    launches = np.zeros((3, 3), dtype=np.float64)
    now, next_tick = 0., 0.
    old_power, old_bound, old_used = 0., 0., 0
    old_region, old_context = 0, 1
    forced_solo, saturated_feedback, reservation_overruns = 0, 0, 0
    max_queued, max_used = 0, 0
    while completed < n:
        next_completion = 1.e30
        for k in range(active_count):
            if finishes[active[k]] < next_completion:
                next_completion = finishes[active[k]]
        a_time = arrival[next_arrival] if next_arrival < n else 1.e30
        next_time = min(a_time, next_completion, next_tick)
        duration = next_time - now
        if duration < -1.e-7:
            raise ValueError("Nonmonotone event clock")
        statistics[old_region, 0] += duration
        if old_used > 0:
            statistics[old_region, 1] += duration
        if old_power > cap:
            statistics[old_region, 2] += duration
            statistics[old_region, 3] += duration * (old_power - cap)
        if old_used > 0 and old_power > old_bound and mode > 0:
            statistics[old_region, 4] += duration
        statistics[old_region, 5] += duration * old_used
        statistics[old_region, 6] += duration * old_power
        now = next_time
        region = 0 if now < test_boundary else (1 if now <= final_arrival else 2)
        dispatch = False
        k = 0
        while k < active_count:
            j = active[k]
            if finishes[j] <= now + 1.e-7:
                used -= nodes[j]
                low_nodes -= nodes[j] * low_flag[j]
                sum_mu -= mu[j]
                sum_var -= sigma[j] ** 2
                active_count -= 1
                active[k] = active[active_count]
                completed += 1
                dispatch = True
            else:
                k += 1
        while next_arrival < n and arrival[next_arrival] <= now + 1.e-7:
            j = next_arrival
            prev[j] = queue_tail
            if queue_tail >= 0:
                nxt[queue_tail] = j
            else:
                queue_head = j
            queue_tail = j
            next_arrival += 1
            queue_count += 1
            dispatch = True
        max_queued = max(max_queued, queue_count)
        tick = next_tick <= now + 1.e-7
        if tick:
            observed = actual_power(active, active_count, starts, now, runtime, offsets, lengths, power, replay_mode)
            update = int(round(now)) % int(feedback_s) == 0
            if update and mode >= 4 and used > 0 and not (mode == 6 and now >= test_boundary):
                r = (observed - sum_mu) / np.sqrt(max(sum_var, 1.))
                bucket = min(max(int((r - RESIDUAL_MIN) / BIN_WIDTH), 0), N_BINS - 1)
                if r < RESIDUAL_MIN or r >= RESIDUAL_MIN + N_BINS * BIN_WIDTH:
                    saturated_feedback += 1
                hist *= 2. ** (-feedback_s / 86400.)
                hist[0, bucket] += 1.
                hist[context(used, low_nodes, capacity), bucket] += 1.
                if risk_target > 0:
                    alpha = min(.4, max(.001, alpha + alpha_gain * (risk_target - int(observed > cap))))
                quantiles = histogram_quantiles(hist, alpha)
                dispatch = True
            next_tick += 20.
        if dispatch and queue_head >= 0:
            # One reservation protects the oldest waiting job. Reservation
            # releases use submitted wall limits, never true future runtime.
            head = queue_head
            reservation = now
            head_bound = upper_bound(mode, sum_mu + mu[head], sum_var + sigma[head] ** 2,
                                     used + nodes[head], low_nodes + nodes[head] * low_flag[head],
                                     capacity, cap, z, quantiles)
            if used + nodes[head] > capacity or (mode > 0 and head_bound > cap):
                for a in range(active_count):
                    releases[a] = max(now + 20., planned[active[a]])
                order_buffer[:active_count] = np.argsort(releases[:active_count])
                remaining_nodes, remaining_low = used, low_nodes
                remaining_mu, remaining_var = sum_mu, sum_var
                reservation = 1.e30
                for a in range(active_count):
                    j = active[order_buffer[a]]
                    remaining_nodes -= nodes[j]
                    remaining_low -= nodes[j] * low_flag[j]
                    remaining_mu -= mu[j]
                    remaining_var -= sigma[j] ** 2
                    bound = upper_bound(mode, remaining_mu + mu[head], remaining_var + sigma[head] ** 2,
                        remaining_nodes + nodes[head], remaining_low + nodes[head] * low_flag[head],
                        capacity, cap, z, quantiles)
                    if remaining_nodes + nodes[head] <= capacity and (mode == 0 or bound <= cap):
                        reservation = releases[order_buffer[a]]
                        break
            count = 0
            j = queue_head
            while j >= 0 and count < WINDOW:
                candidates[count] = j
                wait = now - arrival[j]
                if mode == 0:
                    ranks[count] = -count
                else:
                    ranks[count] = (wait + 600.) / max(mu[j], 100.) if aging else 1. / max(mu[j], 100.)
                    if priority_mode > 0 and rank_runtime is not None:
                        duration_hat = max(60., min(limit[j], rank_runtime[j]))
                        cost = max(mu[j], cap * nodes[j] / capacity, 100.)
                        if priority_mode == 2:
                            q = quantiles[0] if mode == 4 else quantiles[
                                context(used + nodes[j], low_nodes + nodes[j] * low_flag[j], capacity)]
                            cost = max(mu[j] + q * sigma[j],
                                       cap * nodes[j] / capacity, 100.)
                        ranks[count] = (wait + 600.) / (cost * duration_hat)
                    if j == queue_head:
                        ranks[count] = 1.e30
                count += 1
                j = nxt[j]
            ranked = np.argsort(-ranks[:count])
            for c in range(count):
                j = candidates[ranked[c]]
                if used + nodes[j] > capacity:
                    continue
                if j != head and now + limit[j] > reservation + 1.e-7:
                    continue
                bound = upper_bound(mode, sum_mu + mu[j], sum_var + sigma[j] ** 2,
                    used + nodes[j], low_nodes + nodes[j] * low_flag[j], capacity, cap, z, quantiles)
                force = active_count == 0 and j == head and bound > cap
                if mode > 0 and bound > cap and not force:
                    continue
                if force:
                    forced_solo += 1
                    if forced_bounds is not None:
                        forced_bounds[j] = bound
                p, q = prev[j], nxt[j]
                if p >= 0:
                    nxt[p] = q
                else:
                    queue_head = q
                if q >= 0:
                    prev[q] = p
                else:
                    queue_tail = p
                starts[j] = now
                # Only the simulated plant receives the true completion time.
                finishes[j] = now + runtime[j]
                planned[j] = now + limit[j]
                if runtime[j] > limit[j]:
                    reservation_overruns += 1
                active[active_count] = j
                active_count += 1
                used += nodes[j]
                low_nodes += nodes[j] * low_flag[j]
                sum_mu += mu[j]
                sum_var += sigma[j] ** 2
                queue_count -= 1
                if j == head:
                    reservation = 1.e30
                p_actual = actual_power(active, active_count, starts, now, runtime, offsets, lengths, power, replay_mode)
                launch_region = 0 if arrival[j] < test_boundary else 1
                launches[launch_region, 0] += 1
                launches[launch_region, 1] += int(p_actual > cap)
                launches[launch_region, 2] += int(p_actual > bound and mode > 0)
        max_used = max(max_used, used)
        old_power = actual_power(active, active_count, starts, now, runtime, offsets, lengths, power, replay_mode)
        old_bound = upper_bound(mode, sum_mu, sum_var, used, low_nodes, capacity, cap, z, quantiles)
        old_used, old_region = used, region
        old_context = context(used, low_nodes, capacity)
        statistics[region, 7] = max(statistics[region, 7], old_power)
        if tick and used > 0:
            statistics[region, 8] += 1
            statistics[region, 9] += int(old_power > cap)
        if record_trace and tick and int(round(now)) % 60 == 0:
            if trace_count >= len(trace):
                raise ValueError("Telemetry allocation exceeded")
            trace[trace_count] = (now, old_power, old_bound, float(used), float(queue_count), sum_mu,
                                  np.sqrt(max(sum_var, 0.)), low_nodes / max(used, 1),
                                  quantiles[0], quantiles[old_context], float(old_context),
                                  float(active_count), float(region), alpha)
            trace_count += 1
        if now > arrival[-1] + 86400 * 180:
            raise ValueError("Queue did not drain within 180 days")
    diagnostics = np.array([max_queued, max_used, forced_solo, saturated_feedback, reservation_overruns], dtype=np.float64)
    return starts, trace[:trace_count], statistics, launches, diagnostics, hist
