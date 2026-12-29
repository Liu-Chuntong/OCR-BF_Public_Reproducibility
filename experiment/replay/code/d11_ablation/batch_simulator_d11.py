"""Measured-power batch admission; true future traces are confined to the plant."""
import numpy as np
from numba import njit
from simulator import actual_power
from batch_solver import solve_batch

WINDOW = 64
PRICE_MIN = -400.
PRICE_MAX = 3000.


@njit(cache=True)
def innovation_bound(anchored, predicted, measured, used, price):
    base = measured if anchored else predicted
    return max(0., base + price * used)


@njit(cache=True)
def simulate_batch(arrival, runtime, limit, nodes, mu, sigma, low_flag,
                        offsets, lengths, power, anchored, capacity, cap,
                        target, gain, test_boundary, final_arrival,
                        replay_mode=0, frozen=False, initial_price=50.,
                        monitor_interval=20., priority_mode=0, rank_runtime=None,
                        innovation_only=False, batch=True, objective=0,
                        adaptive=True, search_budget=256, joint_head=False,
                        group_ids=None, group_count=None, group_sum=None,
                        learn_duration=False, prior_strength=1., exposure_mode=0,
                        selection_mode=0, greedy_only=False):
    n = len(arrival)
    if group_ids is None:
        group_ids = np.zeros(n, np.int64)
    if group_count is None:
        group_count = np.zeros(1)
    if group_sum is None:
        group_sum = np.zeros(1)
    starts = np.full(n, -1., dtype=np.float64)
    finishes = np.zeros(n)
    planned = np.zeros(n)
    held = np.zeros(n)
    pending = np.zeros(n, dtype=np.int64)
    uncertainty = np.ones(n)
    innovation_square = np.zeros(n)
    innovation_count = np.zeros(n)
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
    risk_used = 0.
    price = initial_price
    price_max = 30000. if innovation_only else PRICE_MAX
    gradient_square = 1.
    solve_count, improve_count = 0, 0
    solve_profit, solve_greedy_profit, solve_upper, solve_expanded = 0., 0., 0., 0.
    improve_over_best_greedy_count = 0
    solve_exact, largest_gap, max_visited = 0, 0., 0.
    # Sample every 64th nontrivial solve; aggregates cover every solve.
    solver_trace = np.empty((max(10000, n * 8), 10))
    solver_trace_count = 0
    selected_ids = np.empty(WINDOW, np.int64)
    weights = np.empty(WINDOW)
    profits = np.empty(WINDOW)
    legacy = np.empty(WINDOW)
    batch_nodes = np.empty(WINDOW, np.int64)
    max_ticks = int((arrival[-1] + np.sum(runtime * nodes) / capacity
                     + np.max(runtime) + 86400 * 180) / monitor_interval) + 10
    trace = np.empty((max_ticks // max(1, int(60 / monitor_interval)) + 100, 14))
    trace_count = 0
    statistics = np.zeros((3, 10))
    launches = np.zeros((3, 3))
    # Price endpoints, weighted increments, lower/upper reflection, samples.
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
                if learn_duration:
                    g = group_ids[j]
                    group_count[g] += 1.
                    group_sum[g] += runtime[j]
                used -= nodes[j]
                predicted -= mu[j]
                measured -= held[j]
                pending_nodes -= pending[j] * nodes[j]
                risk_used -= uncertainty[j] * nodes[j]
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
                step = gain
                if adaptive:
                    gradient_square += error ** 2
                    step = cap / capacity / np.sqrt(gradient_square)
                raw_price = price + step * error * monitor_interval / 20.
                new_price = min(price_max, max(PRICE_MIN, raw_price))
                account[r, 2] += step * error * monitor_interval / 20.
                account[r, 3] += max(PRICE_MIN - raw_price, 0.)
                account[r, 4] += max(raw_price - price_max, 0.)
                account[r, 5] += monitor_interval / 20.
                price = new_price
                account[r, 1] = price
            measured = 0.
            pending_nodes = 0
            risk_used = 0.
            for a in range(count):
                j = active[a]
                elapsed = now - starts[j]
                position = int(elapsed / runtime[j] * lengths[j]) if replay_mode == 0 else int(elapsed / 20.)
                position = min(max(position, 0), lengths[j] - 1)
                observation = power[offsets[j] + position]
                if exposure_mode and pending[j] == 0:
                    innovation_count[j] += 1.
                    innovation_square[j] += ((observation - held[j]) / max(sigma[j], 1.)) ** 2
                    uncertainty[j] = np.sqrt(
                        (1. + innovation_square[j]) / (1. + innovation_count[j]))
                held[j] = observation
                measured += held[j]
                risk_used += nodes[j] * uncertainty[j]
                pending[j] = 0
            next_tick += monitor_interval
            dispatch = True
        if dispatch and head >= 0:
            first = head
            reservation = now
            charged = risk_used if exposure_mode else (pending_nodes if innovation_only else used)
            upper = innovation_bound(anchored, predicted + mu[first], measured + mu[first],
                                     charged + nodes[first], price)
            if used + nodes[first] > capacity or upper > cap:
                for a in range(count):
                    releases[a] = max(now + monitor_interval, planned[active[a]])
                ordered[:count] = np.argsort(releases[:count])
                rem_nodes, rem_pred, rem_meter = used, predicted, measured
                rem_pending = pending_nodes
                rem_risk = risk_used
                reservation = 1.e30
                for a in range(count):
                    j = active[ordered[a]]
                    rem_nodes -= nodes[j]
                    rem_pred -= mu[j]
                    rem_meter -= held[j]
                    rem_pending -= pending[j] * nodes[j]
                    rem_risk -= uncertainty[j] * nodes[j]
                    upper = innovation_bound(anchored, rem_pred + mu[first], rem_meter + mu[first],
                                             (rem_risk if exposure_mode else (
                                                 rem_pending if innovation_only else rem_nodes)) + nodes[first], price)
                    if rem_nodes + nodes[first] <= capacity and upper <= cap:
                        reservation = releases[ordered[a]]
                        break
            candidate_count = 0
            j = head
            while j >= 0 and candidate_count < WINDOW:
                candidates[candidate_count] = j
                duration_hat = max(60., min(limit[j], rank_runtime[j]))
                if learn_duration:
                    g = group_ids[j]
                    estimate = (group_sum[g] + prior_strength * rank_runtime[j]) / (
                        group_count[g] + prior_strength)
                    duration_hat = max(60., min(limit[j], estimate))
                benefit = 1. + (now - arrival[j] + monitor_interval / 2.) / duration_hat
                if objective == 1:
                    benefit = now - arrival[j] + monitor_interval / 2.
                elif objective == 2:
                    benefit /= duration_hat
                elif objective == 3:
                    benefit = now - arrival[j] + 600.
                elif objective == 4:
                    benefit = 1. / duration_hat
                elif objective == 5:
                    benefit = 1.
                elif objective == 6:
                    volume = duration_hat * max(nodes[j] / capacity, mu[j] / cap)
                    benefit = 1. / max(volume, 1.e-9)
                elif objective == 7:
                    volume = duration_hat * (nodes[j] / capacity + mu[j] / cap)
                    benefit = 1. / max(volume, 1.e-9)
                elif objective == 8:
                    benefit = 1. / np.sqrt(duration_hat)
                elif objective == 9:
                    benefit = 1. / duration_hat ** 1.5
                elif objective == 10:
                    benefit = 1. / max(duration_hat * nodes[j], 1.)
                elif objective == 11:
                    benefit = 1. / max(duration_hat * mu[j] / cap, 1.e-9)
                profits[candidate_count] = benefit
                ranks[candidate_count] = benefit / max(
                    nodes[j] / max(capacity - used, 1) +
                    max(mu[j] + price * nodes[j], 0.) / max(cap, 1.), 1.e-12)
                if j == head:
                    ranks[candidate_count] = 1.e30
                candidate_count += 1
                j = nxt[j]
            rank_order = np.argsort(-ranks[:candidate_count])
            # Head gets the same mandatory opportunity as EASY/MIR.
            # Remaining starts are decided simultaneously by the batch oracle.
            chosen_count = 0
            head_upper = innovation_bound(anchored, predicted + mu[first],
                measured + mu[first], charged + nodes[first], price)
            head_feasible = used + nodes[first] <= capacity and (
                head_upper <= cap or count == 0)
            if head_feasible and not joint_head:
                selected_ids[0] = first
                chosen_count = 1
                temp_nodes = used + nodes[first]
                temp_risk = charged + nodes[first]
                temp_base = (measured if anchored else predicted) + mu[first]
                reservation = 1.e30
            else:
                temp_nodes = used
                temp_risk = charged
                temp_base = measured if anchored else predicted
                if joint_head and head_feasible:
                    reservation = 1.e30
                if joint_head and count == 0 and head_upper > cap:
                    selected_ids[0] = first
                    chosen_count = 1
            if batch and not (head_feasible and head_upper > cap):
                eligible = np.empty(WINDOW, np.int64)
                eligible_count = 0
                for c in range(candidate_count):
                    j = candidates[c]
                    if (j == first and not joint_head) or nodes[j] + temp_nodes > capacity:
                        continue
                    if now + limit[j] > reservation + 1.e-7:
                        continue
                    eligible[eligible_count] = j
                    weights[eligible_count] = mu[j] + price * nodes[j]
                    profits[eligible_count] = profits[c]
                    batch_nodes[eligible_count] = nodes[j]
                    legacy[eligible_count] = (now - arrival[j] + 600.) / max(mu[j], 100.)
                    eligible_count += 1
                if eligible_count:
                    mask, info = solve_batch(batch_nodes[:eligible_count],
                        weights[:eligible_count], profits[:eligible_count],
                        capacity - temp_nodes, cap - temp_base - price * temp_risk,
                        legacy[:eligible_count], search_budget, greedy_only)
                    solve_count += 1
                    solve_profit += info[0]
                    solve_greedy_profit += info[6]
                    improve_over_best_greedy_count += int(info[0] > info[6] + 1.e-7)
                    solve_upper += info[1]
                    solve_expanded += info[2]
                    gap = (info[1] - info[0]) / max(info[1], 1.e-12)
                    largest_gap = max(largest_gap, gap)
                    solve_exact += int(info[1] - info[0] < 1.e-7)
                    improve_count += int(info[0] > info[3] + 1.e-7)
                    max_visited = max(max_visited, info[2])
                    if solve_count % 64 == 0 and solver_trace_count < len(solver_trace):
                        solver_trace[solver_trace_count] = (
                            now, info[0], info[1], info[2], info[3], info[4],
                            info[5], float(np.sum(mask)), price, float(region))
                        solver_trace_count += 1
                    # Commit negative signed costs first. No measured power
                    # from these newly started jobs enters the batch decision.
                    for phase in range(2):
                        for c in range(eligible_count):
                            if mask[c] and (weights[c] < 0.) == (phase == 0):
                                selected_ids[chosen_count] = eligible[c]
                                chosen_count += 1
            elif not batch:
                if selection_mode == 0:
                    order = rank_order
                else:
                    order = np.arange(candidate_count)
                if selection_mode == 2 and not head_feasible:
                    chosen_count = 0
                else:
                    for c in range(candidate_count):
                        j = candidates[order[c]]
                        if j == first:
                            continue
                        selected_ids[chosen_count] = j
                        chosen_count += 1
            for c in range(chosen_count):
                j = selected_ids[c]
                if used + nodes[j] > capacity:
                    if selection_mode == 2:
                        break
                    continue
                if j != first and now + limit[j] > reservation + 1.e-7:
                    if selection_mode == 2:
                        break
                    continue
                upper = innovation_bound(anchored, predicted + mu[j], measured + mu[j],
                                         (risk_used if exposure_mode else (
                                             pending_nodes if innovation_only else used)) + nodes[j], price)
                force = count == 0 and j == first and upper > cap
                if upper > cap and not force and not batch:
                    if selection_mode == 2:
                        break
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
                risk_used += nodes[j] * uncertainty[j]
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
        charged_nodes = risk_used if exposure_mode else (pending_nodes if innovation_only else used)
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
        step = gain
        if adaptive:
            gradient_square += error ** 2
            step = cap / capacity / np.sqrt(gradient_square)
        raw_price = price + step * error * monitor_interval / 20.
        account[r, 2] += step * error * monitor_interval / 20.
        account[r, 3] += max(PRICE_MIN - raw_price, 0.)
        account[r, 4] += max(raw_price - price_max, 0.)
        account[r, 5] += monitor_interval / 20.
        price = min(price_max, max(PRICE_MIN, raw_price))
        account[r, 1] = price
    diagnostics = np.array([max_queued, max_used, forced, 0., overruns])
    solver_summary = np.array([solve_count, improve_count, solve_profit,
        solve_greedy_profit, solve_upper, solve_expanded, solve_exact,
        largest_gap, max_visited, improve_over_best_greedy_count])
    return (starts, trace[:trace_count], statistics, launches, diagnostics,
            account, solver_trace[:solver_trace_count], solver_summary)
