"""Opt-in two-pool and impaired-telemetry replay for the D14 experiments."""
import numpy as np
from numba import njit

from batch_solver import solve_batch
from simulator import BIN_WIDTH, N_BINS, RESIDUAL_MIN, context, histogram_quantiles, upper_bound


@njit(cache=True)
def solve_pools(node, pool, watt, profit, cap, watt_cap, legacy, limit=256):
    if np.min(pool) == np.max(pool):
        return solve_batch(node, watt, profit, cap[pool[0]], watt_cap, legacy, limit)[0]
    density = profit / (node / np.maximum(cap[pool], 1) +
                        np.maximum(watt, 0) / max(abs(watt_cap), 1))
    order = np.argsort(-density)
    n = len(node)
    winner = np.zeros(n, np.int64)
    best = 0.
    for score in (legacy, density, profit/node, profit):
        priority = np.argsort(-score)
        take = np.zeros(n, np.int64)
        left = cap.copy()
        cost, value = 0., 0.
        for phase in range(2):
            for k in priority:
                if (watt[k] < 0) != (phase == 0) or node[k] > left[pool[k]]:
                    continue
                if phase == 1 and cost + watt[k] > watt_cap + 1.e-7:
                    continue
                left[pool[k]] -= node[k]
                cost += watt[k]
                value += profit[k]
                take[k] = 1
        if cost <= watt_cap + 1.e-7 and value > best:
            winner, best = take, value
    # Relax each pool's capacity and signed power with nonnegative multipliers.
    # The resulting suffix bounds remain valid when corrected power costs are negative.
    scales = np.array([max(cap[0], 1), max(cap[1], 1), max(abs(watt_cap), 1.)])
    slopes = np.array([0., .25, 1., 4., 16., 1.e6])
    weights = np.zeros((len(slopes), 3))
    suffix = np.zeros((len(slopes), n+1))
    neg = np.zeros(n+1)
    for depth in range(n-1, -1, -1):
        neg[depth] = neg[depth+1] + min(watt[order[depth]], 0.)
    for k in range(len(slopes)):
        a = 0. if k == len(slopes)-1 else 1.
        b = 1. if a == 0 else slopes[k]
        costs = a * node / scales[pool] + b * watt / scales[2]
        room = a * (cap[0]/scales[0] + cap[1]/scales[1]) + b*watt_cap/scales[2]
        ratio = np.full(n, -1.)
        for j in range(n):
            if costs[j] <= 0:
                room -= costs[j]
            else:
                ratio[j] = profit[j]/costs[j]
        threshold = 0.
        for j in np.argsort(-ratio):
            if costs[j] <= 0:
                continue
            if costs[j] > room:
                threshold = ratio[j]
                break
            room -= costs[j]
        weights[k, 0] = a*threshold/scales[0]
        weights[k, 1] = a*threshold/scales[1]
        weights[k, 2] = b*threshold/scales[2]
        for depth in range(n-1, -1, -1):
            j = order[depth]
            suffix[k, depth] = suffix[k, depth+1] + max(
                0., profit[j] - weights[k, pool[j]]*node[j] - weights[k, 2]*watt[j])
    depths = np.zeros(n+2, np.int64)
    rooms = np.empty((n+2, 2), np.int64)
    rooms[0] = cap
    wr = np.zeros(n+2)
    wr[0] = watt_cap
    val = np.zeros(n+2)
    bits = np.zeros(n+2, np.uint64)
    live, expanded = 1, 0
    while live and expanded < limit:
        live -= 1
        depth, c0, c1, wleft, objective, mask = depths[live], rooms[live, 0], rooms[live, 1], wr[live], val[live], bits[live]
        if c0 < 0 or c1 < 0 or wleft + 1.e-7 < neg[depth]:
            continue
        ub = 1.e300
        for k in range(len(slopes)):
            ub = min(ub, objective+weights[k, 0]*c0+weights[k, 1]*c1+weights[k, 2]*wleft+suffix[k, depth])
        if ub <= best+1.e-8:
            continue
        if wleft >= -1.e-7 and objective > best:
            best = objective
            for j in range(n):
                winner[j] = (mask >> np.uint64(j)) & np.uint64(1)
        expanded += 1
        if depth == n:
            continue
        j = order[depth]
        for take in range(2):
            depths[live] = depth+1
            rooms[live, 0] = c0-take*node[j]*(pool[j] == 0)
            rooms[live, 1] = c1-take*node[j]*(pool[j] == 1)
            wr[live] = wleft-take*watt[j]
            val[live] = objective+take*profit[j]
            bits[live] = mask | (np.uint64(take) << np.uint64(j))
            live += 1
    for p in range(2):
        assert np.sum(winner*node*(pool == p)) <= cap[p]
    assert not np.any(winner) or np.sum(winner*watt) <= watt_cap+1.e-5
    return winner


@njit(cache=True)
def job_w(j, elapsed, runtime, offsets, lengths, samples, pool, scales):
    position = min(int(elapsed / runtime[j] * lengths[j]), lengths[j]-1)
    return np.float64(samples[offsets[j]+position]) * scales[pool[j]]


@njit(cache=True)
def power_at(active, count, starts, now, runtime, offsets, lengths, samples, pool, scales):
    total = 0.
    for k in range(count):
        j = active[k]
        total += job_w(j, now-starts[j], runtime, offsets, lengths, samples, pool, scales)
    return total


@njit(cache=True)
def baseline_bound(method, mean, variance, mu, sigma, parameter):
    if method == 5:
        return mean + mu + parameter * np.sqrt(max(variance + sigma * sigma, 0.))
    return (mean + mu) * (1. + parameter)


@njit(cache=True)
def replay(arrival, runtime, limit, nodes, mu, sigma, low, offsets, lengths, samples,
           pred_runtime, pool, caps, scales, method, budget, target, gain, prior,
           period, delay, drops, cut):
    n = len(arrival)
    capacity = np.sum(caps)
    assert delay % period == 0
    d = delay // period
    meter = np.zeros((d+2, 6))
    upper_clip, lower_clip, updates, forced = 0., 0., 0, 0
    loss, admitted_readings, age_sum, held_uses = 0, 0, 0., 0
    st = np.full(n, -1.)
    finish, planned, anchor = np.zeros(n), np.zeros(n), np.zeros(n)
    pending = np.ones(n, np.int64)
    q, squares, increments = np.ones(n), np.zeros(n), np.zeros(n)
    sample_time = np.full(n, -1.)
    nxt, prev = np.full(n, -1, np.int64), np.full(n, -1, np.int64)
    active = np.empty(capacity+1, np.int64)
    releases = np.empty(capacity+1)
    candidates = np.empty(n, np.int64)
    scores, rewards = np.empty(n), np.empty(n)
    selected = np.empty(n, np.int64)
    available = np.zeros(2, np.int64)
    count, incoming, completed, head, tail = 0, 0, 0, -1, -1
    used, low_used = 0, 0
    predicted, variance, measured, exposure = 0., 0., 0., 0.
    price, alpha = 50., .05
    hist = prior.copy()
    quantiles = histogram_quantiles(hist, alpha)
    grid_counts = np.zeros(2, np.int64)
    tick_index = 0
    residual = method == 3 or method == 4
    batch = method < 2
    while completed < n:
        end = 1.e30
        for k in range(count):
            end = min(end, finish[active[k]])
        a_time = arrival[incoming] if incoming < n else 1.e30
        next_tick = tick_index*period
        now = min(a_time, end, next_tick)
        assert now <= arrival[-1]+180*86400
        dispatch = False
        k = 0
        while k < count:
            j = active[k]
            if finish[j] <= now+1.e-7:
                used -= nodes[j]
                available[pool[j]] -= nodes[j]
                low_used -= nodes[j]*low[j]
                predicted -= mu[j]
                variance -= sigma[j]**2
                measured -= anchor[j]
                exposure -= nodes[j]*q[j]
                count -= 1
                active[k] = active[count]
                completed += 1
                dispatch = True
            else:
                k += 1
        while incoming < n and arrival[incoming] <= now+1.e-7:
            j = incoming
            prev[j] = tail
            if tail == -1:
                head = j
            else:
                nxt[tail] = j
            tail = j
            incoming += 1
            dispatch = True
        tick = now >= next_tick-1.e-7
        if tick:
            i = tick_index
            assert i < len(drops)
            drop = drops[i]
            if now >= cut:
                loss += int(drop)
            if residual:
                slot = meter[i % len(meter)]
                slot[0] = 0.
                if not drop and used > 0:
                    # The histogram sees pre-dispatch power and matching prediction context.
                    w = power_at(active, count, st, now, runtime, offsets, lengths, samples, pool, scales)
                    slot[0], slot[1], slot[2] = 1., w, predicted
                    slot[3], slot[4], slot[5] = variance, used, low_used
                if i >= d:
                    logged = meter[(i-d) % len(meter)]
                    if logged[0] and (i-d)*period % max(20, period) == 0:
                        value = (logged[1]-logged[2])/np.sqrt(max(logged[3], 1.))
                        bucket = min(max(int((value-RESIDUAL_MIN)/BIN_WIDTH), 0), N_BINS-1)
                        hist *= 2.**(-period/86400.)
                        hist[0, bucket] += 1.
                        hist[context(logged[4], logged[5], capacity), bucket] += 1.
                        alpha = min(.4, max(.001, alpha+(gain if period == 20 else gain*period/20.)*(target-int(logged[1]>budget))))
                        quantiles = histogram_quantiles(hist, alpha)
                        updates += int(now >= cut)
                        dispatch = True
            else:
                if i > d:
                    logged = meter[(i-d-1) % len(meter)]
                    if logged[0] and method <= 2:
                        raw = price+gain*(logged[1]-target)*period/20.
                        upper_clip += max(raw-3000., 0.) if now >= cut else 0.
                        lower_clip += max(-400.-raw, 0.) if now >= cut else 0.
                        price = min(3000., max(-400., raw))
                        updates += int(now >= cut)
                measured = 0.
                exposure = 0.
                for k in range(count):
                    j = active[k]
                    t = now-delay
                    valid = i >= d and not drops[i-d] and st[j] < t
                    if valid:
                        w = job_w(j, t-st[j], runtime, offsets, lengths, samples, pool, scales)
                        if method == 0 and pending[j] == 0:
                            increments[j] += 1.
                            squares[j] += ((w-anchor[j])/max(sigma[j], 1.))**2
                            q[j] = np.sqrt((1.+squares[j])/(1.+increments[j]))
                        anchor[j], pending[j], sample_time[j] = w, 0, t
                        admitted_readings += int(now >= cut)
                    if now >= cut and sample_time[j] >= 0:
                        age_sum += now-sample_time[j]
                        held_uses += 1
                    measured += anchor[j]
                    exposure += nodes[j]*q[j]
                if method < 5:
                    dispatch = True
            tick_index += 1
        if dispatch and head >= 0:
            first = head
            p = pool[first]
            if residual:
                use = upper_bound(method+1, predicted+mu[first], variance+sigma[first]**2,
                                  used+nodes[first], low_used+nodes[first]*low[first], capacity, budget, 0., quantiles)
            elif method >= 5:
                use = baseline_bound(method, predicted, variance, mu[first], sigma[first], gain)
            else:
                charge = exposure if method == 0 else used
                use = max(0., measured+mu[first]+(charge+nodes[first])*price)
            reservation = now
            place = available[p]+nodes[first] <= caps[p]
            if not place or use > budget:
                for k in range(count):
                    releases[k] = max(now+period, planned[active[k]])
                rem_pool, rem, rl = available[p], used, low_used
                rp, rv, rm, rq = predicted, variance, measured, exposure
                reservation = 1.e30
                for k in np.argsort(releases[:count]):
                    j = active[k]
                    rem_pool -= nodes[j]*(pool[j] == p)
                    rem -= nodes[j]
                    rl -= nodes[j]*low[j]
                    rp -= mu[j]
                    rv -= sigma[j]**2
                    rm -= anchor[j]
                    rq -= nodes[j]*q[j]
                    if residual:
                        bound = upper_bound(method+1, rp+mu[first], rv+sigma[first]**2, rem+nodes[first],
                                            rl+nodes[first]*low[first], capacity, budget, 0., quantiles)
                    elif method >= 5:
                        bound = baseline_bound(method, rp, rv, mu[first], sigma[first], gain)
                    else:
                        bound = max(0., rm+mu[first]+((rq if method == 0 else rem)+nodes[first])*price)
                    if rem_pool+nodes[first] <= caps[p] and bound <= budget:
                        reservation = releases[k]
                        break
            m, j = 0, head
            candidate_limit = n if method == 5 else 64
            while j >= 0 and m < candidate_limit:
                candidates[m] = j
                duration = max(60., min(limit[j], pred_runtime[j]))
                rewards[m] = (1./max(duration*max(nodes[j]/caps[pool[j]], mu[j]/budget), 1.e-9)
                              if method == 0 else 1./duration)
                if method == 5:
                    scores[m] = ((now-arrival[j]+limit[j])/max(limit[j], 1.) /
                                 max(mu[j]+gain*sigma[j], 1.))
                elif method == 6:
                    scores[m] = -m
                else:
                    scores[m] = ((now-arrival[j]+600.)/max(mu[j], 100.) if j != first else 1.e30)
                if j == first:
                    scores[m] = 1.e30
                m += 1
                j = nxt[j]
            n_selected = 0
            if batch:
                head_allowed = place and (use <= budget or count == 0)
                left = caps-available
                temp_base, temp_risk = measured, charge
                if head_allowed:
                    selected[0], n_selected = first, 1
                    left[p] -= nodes[first]
                    temp_base += mu[first]
                    temp_risk += nodes[first]
                    reservation = 1.e30
                if not (head_allowed and use > budget):
                    ids = np.empty(m, np.int64)
                    values, weights = np.empty(m), np.empty(m)
                    ell = 0
                    for k in range(m):
                        j = candidates[k]
                        if j == first or nodes[j] > left[pool[j]] or now+limit[j] > reservation+1.e-7:
                            continue
                        ids[ell], values[ell], weights[ell] = j, rewards[k], mu[j]+price*nodes[j]
                        ell += 1
                    if ell:
                        ii = ids[:ell]
                        weight = weights[:ell]
                        ranking = (now-arrival[ii]+600.)/np.maximum(mu[ii], 100.)
                        mask = solve_pools(nodes[ii], pool[ii], weight, values[:ell], left,
                                           budget-temp_base-price*temp_risk, ranking)
                        for phase in range(2):
                            for k in range(ell):
                                if mask[k] and (weight[k] < 0.) == (phase == 0):
                                    selected[n_selected] = ids[k]
                                    n_selected += 1
            else:
                selected[:m] = candidates[np.argsort(-scores[:m])]
                n_selected = m
            for k in range(n_selected):
                j = selected[k]
                p = pool[j]
                if available[p]+nodes[j] > caps[p] or (j != first and now+limit[j] > reservation+1.e-7):
                    continue
                if residual:
                    bound = upper_bound(method+1, predicted+mu[j], variance+sigma[j]**2,
                                        used+nodes[j], low_used+nodes[j]*low[j], capacity, budget, 0., quantiles)
                elif method >= 5:
                    bound = baseline_bound(method, predicted, variance, mu[j], sigma[j], gain)
                else:
                    bound = max(0., measured+mu[j]+((exposure if method == 0 else used)+nodes[j])*price)
                force = count == 0 and j == first and bound > budget
                if not batch and not force and bound > budget:
                    continue
                forced += int(force and now >= cut)
                prv, fol = prev[j], nxt[j]
                if prv >= 0:
                    nxt[prv] = fol
                else:
                    head = fol
                if fol >= 0:
                    prev[fol] = prv
                else:
                    tail = prv
                st[j], finish[j], planned[j] = now, now+runtime[j], now+limit[j]
                anchor[j] = mu[j]
                active[count] = j
                count += 1
                used += nodes[j]
                available[p] += nodes[j]
                low_used += nodes[j]*low[j]
                predicted += mu[j]
                variance += sigma[j]**2
                measured += mu[j]
                exposure += nodes[j]
                if j == first:
                    reservation = 1.e30
        if tick:
            w = power_at(active, count, st, now, runtime, offsets, lengths, samples, pool, scales)
            if not residual:
                slot = meter[(tick_index-1) % len(meter)]
                slot[0], slot[1] = int(not drop and used > 0), int(w > budget)
            if now >= cut and used > 0:
                grid_counts[0] += 1
                grid_counts[1] += int(w > budget)
    return st, grid_counts, np.array([updates, loss, admitted_readings, age_sum/max(1, held_uses),
                                      upper_clip, lower_clip, forced])


@njit(cache=True)
def independent_grid(starts, runtime, nodes, offsets, lengths, samples, pool, scales, step):
    n = int(np.max(starts+runtime)/step)+2
    power, occupancy = np.zeros(n), np.zeros((2, n), np.int32)
    for j in range(len(starts)):
        for k in range(int(np.ceil(starts[j]/step)), int(np.ceil((starts[j]+runtime[j])/step))):
            power[k] += job_w(j, k*step-starts[j], runtime, offsets, lengths, samples, pool, scales)
            occupancy[pool[j], k] += nodes[j]
    return power, occupancy
