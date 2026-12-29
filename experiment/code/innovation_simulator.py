"""Causal measured-power admission with a single signed risk-price state."""
import numpy as np
from numba import njit
from simulator import actual_power

WINDOW = 64
PRICE_MIN = -400.
PRICE_MAX = 3000.


@njit(cache=True)
def innovation_bound(anchored, predicted, measured, used, price):
    base = measured if anchored else predicted
    return max(0., base + price * used)


@njit(cache=True)
def simulate_innovation(arrival, runtime, limit, nodes, mu, sigma, low_flag,
                        offsets, lengths, power, anchored, capacity, cap,
                        target, gain, test_boundary, final_arrival,
                        replay_mode=0, frozen=False, initial_price=50.,
                        monitor_interval=20., priority_mode=0, rank_runtime=None,
                        innovation_only=False):
    n = len(arrival)
    starts = np.full(n, -1., dtype=np.float64)
    finishes = np.zeros(n)
    planned = np.zeros(n)
    held = np.zeros(n)
    pending = np.zeros(n, dtype=np.int64)
    nxt = np.full(n, -1, dtype=np.int64)
    prev = np.full(n, -1, dtype=np.int64)
    active = np.empty(capacity + 8, dtype=np.int64)
    candidates = np.empty(WINDOW, dtype=np.int64)
    ranks = np.empty(WINDOW)
    releases = np.empty(capacity + 8)
    ordered = np.empty(capacity + 8, dtype=np.int64)
    head, tail = -1, -1
    count, incoming, completed, queued = 0, 0, 0, 0
    used, predicted, measured, pending_nodes = 0, 0., 0., 0
    price = initial_price
    price_max = 30000. if innovation_only else PRICE_MAX
    max_ticks = int((arrival[-1] + np.sum(runtime * nodes) / capacity
                     + np.max(runtime) + 86400 * 180) / monitor_interval) + 10
    trace = np.empty((max_ticks // max(1, int(60 / monitor_interval)) + 100, 14))
    trace_count = 0
    statistics = np.zeros((3, 10))
    launches = np.zeros((3, 3))
    # price start/end, sum of feedback errors, lower/upper reflection, samples
    account = np.zeros((3, 6))
    account[:, 0] = initial_price
    account[:, 1] = initial_price
    now, next_tick = 0., 0.
    old_power, old_bound, old_used, old_region = 0., 0., 0, 0
    last_tick_region, last_tick_active, last_tick_over = 0, False, False
    last_tick_pending = False
    max_queued, max_used, forced, overruns = 0, 0, 0, 0
    while completed < n:
        completion = 1.e30
        for k in range(count):
            completion = min(completion, finishes[active[k]])
        a_time = arrival[incoming] if incoming < n else 1.e30
        event_time = min(a_time, completion, next_tick)
        duration = event_time - now
        if duration < -1.e-7:
            raise ValueError("Nonmonotone event clock")
        statistics[old_region, 0] += duration
        if old_used > 0:
            statistics[old_region, 1] += duration
        if old_power > cap:
            statistics[old_region, 2] += duration
            statistics[old_region, 3] += duration * (old_power - cap)
        if old_used > 0 and old_power > old_bound:
            statistics[old_region, 4] += duration
        statistics[old_region, 5] += duration * old_used
        statistics[old_region, 6] += duration * old_power
        now = event_time
        region = 0 if now < test_boundary else (1 if now <= final_arrival else 2)
        dispatch = False
        k = 0
        while k < count:
            j = active[k]
            if finishes[j] <= now + 1.e-7:
                used -= nodes[j]
                predicted -= mu[j]
                measured -= held[j]
                pending_nodes -= pending[j] * nodes[j]
                count -= 1
                active[k] = active[count]
                completed += 1
                dispatch = True
            else:
                k += 1
        while incoming < n and arrival[incoming] <= now + 1.e-7:
            j = incoming
            prev[j] = tail
            if tail >= 0:
                nxt[tail] = j
            else:
                head = j
            tail = j
            incoming += 1
            queued += 1
            dispatch = True
        max_queued = max(max_queued, queued)
        tick = next_tick <= now + 1.e-7
        if tick:
            # Only the previous post-decision meter reading changes the price.
            if last_tick_pending and last_tick_active and not frozen:
                r = last_tick_region
                if account[r, 5] == 0:
                    account[r, 0] = price
                error = int(last_tick_over) - target
                raw_price = price + gain * error * monitor_interval / 20.
                new_price = min(price_max, max(PRICE_MIN, raw_price))
                account[r, 2] += error * monitor_interval / 20.
                account[r, 3] += max(PRICE_MIN - raw_price, 0.)
                account[r, 4] += max(raw_price - price_max, 0.)
                account[r, 5] += monitor_interval / 20.
                price = new_price
                account[r, 1] = price
            measured = 0.
            pending_nodes = 0
            for a in range(count):
                j = active[a]
                elapsed = now - starts[j]
                position = int(elapsed / runtime[j] * lengths[j]) if replay_mode == 0 else int(elapsed / 20.)
                position = min(max(position, 0), lengths[j] - 1)
                held[j] = power[offsets[j] + position]
                measured += held[j]
                pending[j] = 0
            next_tick += monitor_interval
            dispatch = True
        if dispatch and head >= 0:
            first = head
            reservation = now
            upper = innovation_bound(anchored, predicted + mu[first], measured + mu[first],
                                     (pending_nodes if innovation_only else used) + nodes[first], price)
            if used + nodes[first] > capacity or upper > cap:
                for a in range(count):
                    releases[a] = max(now + monitor_interval, planned[active[a]])
                ordered[:count] = np.argsort(releases[:count])
                rem_nodes, rem_pred, rem_meter = used, predicted, measured
                rem_pending = pending_nodes
                reservation = 1.e30
                for a in range(count):
                    j = active[ordered[a]]
                    rem_nodes -= nodes[j]
                    rem_pred -= mu[j]
                    rem_meter -= held[j]
                    rem_pending -= pending[j] * nodes[j]
                    upper = innovation_bound(anchored, rem_pred + mu[first], rem_meter + mu[first],
                                             (rem_pending if innovation_only else rem_nodes) + nodes[first], price)
                    if rem_nodes + nodes[first] <= capacity and upper <= cap:
                        reservation = releases[ordered[a]]
                        break
            candidate_count = 0
            j = head
            while j >= 0 and candidate_count < WINDOW:
                candidates[candidate_count] = j
                ranks[candidate_count] = (now - arrival[j] + 600.) / max(mu[j], 100.)
                if priority_mode > 0 and rank_runtime is not None:
                    duration_hat = max(60., min(limit[j], rank_runtime[j]))
                    cost = max(mu[j], cap * nodes[j] / capacity, 100.)
                    if priority_mode == 2:
                        cost = max(mu[j] + price * nodes[j],
                                   cap * nodes[j] / capacity, 100.)
                    if priority_mode == 3:
                        cost = max(mu[j] + price * nodes[j], 100.)
                    if priority_mode == 4:
                        cost = max(mu[j], 100.)
                    ranks[candidate_count] = (now - arrival[j] + 600.) / (cost * duration_hat)
                if j == head:
                    ranks[candidate_count] = 1.e30
                candidate_count += 1
                j = nxt[j]
            rank_order = np.argsort(-ranks[:candidate_count])
            for c in range(candidate_count):
                j = candidates[rank_order[c]]
                if used + nodes[j] > capacity:
                    continue
                if j != first and now + limit[j] > reservation + 1.e-7:
                    continue
                upper = innovation_bound(anchored, predicted + mu[j], measured + mu[j],
                                         (pending_nodes if innovation_only else used) + nodes[j], price)
                force = count == 0 and j == first and upper > cap
                if upper > cap and not force:
                    continue
                forced += int(force)
                p, q = prev[j], nxt[j]
                if p >= 0:
                    nxt[p] = q
                else:
                    head = q
                if q >= 0:
                    prev[q] = p
                else:
                    tail = p
                starts[j] = now
                finishes[j] = now + runtime[j]
                planned[j] = now + limit[j]
                held[j] = mu[j]
                pending[j] = 1
                pending_nodes += nodes[j]
                active[count] = j
                count += 1
                used += nodes[j]
                predicted += mu[j]
                measured += held[j]
                queued -= 1
                overruns += int(runtime[j] > limit[j])
                if j == first:
                    reservation = 1.e30
                physical = actual_power(active, count, starts, now, runtime, offsets, lengths, power, replay_mode)
                launch_region = 0 if arrival[j] < test_boundary else 1
                launches[launch_region, 0] += 1
                launches[launch_region, 1] += int(physical > cap)
                launches[launch_region, 2] += int(physical > upper)
        max_used = max(max_used, used)
        old_power = actual_power(active, count, starts, now, runtime, offsets, lengths, power, replay_mode)
        charged_nodes = pending_nodes if innovation_only else used
        old_bound = innovation_bound(anchored, predicted, measured, charged_nodes, price)
        old_used, old_region = used, region
        statistics[region, 7] = max(statistics[region, 7], old_power)
        if tick:
            last_tick_region = region
            last_tick_active = used > 0
            last_tick_over = old_power > cap
            last_tick_pending = True
            if used > 0:
                statistics[region, 8] += 1
                statistics[region, 9] += int(old_power > cap)
            if int(round(now)) % 60 == 0:
                trace[trace_count] = (now, old_power, old_bound, float(used), float(queued), predicted,
                                      measured, price, price * charged_nodes, float(count), float(region),
                                      target, 1. if last_tick_over else 0., float(anchored))
                trace_count += 1
        if now > arrival[-1] + 86400 * 180:
            raise ValueError("Queue did not drain within 180 days")
    # Flush the final observed sample for exact pathwise accounting.
    if last_tick_pending and last_tick_active and not frozen:
        r = last_tick_region
        if account[r, 5] == 0:
            account[r, 0] = price
        error = int(last_tick_over) - target
        raw_price = price + gain * error * monitor_interval / 20.
        account[r, 2] += error * monitor_interval / 20.
        account[r, 3] += max(PRICE_MIN - raw_price, 0.)
        account[r, 4] += max(raw_price - price_max, 0.)
        account[r, 5] += monitor_interval / 20.
        price = min(price_max, max(PRICE_MIN, raw_price))
        account[r, 1] = price
    diagnostics = np.array([max_queued, max_used, forced, 0., overruns])
    return starts, trace[:trace_count], statistics, launches, diagnostics, account
