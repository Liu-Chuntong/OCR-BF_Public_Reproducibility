"""Signed-power two-resource knapsack with an anytime dual certificate."""
import numpy as np
from numba import njit


@njit(cache=True)
def solve_batch(node, watt, profit, node_cap, watt_cap, legacy_rank,
                max_expansions=256, greedy_only=False):
    m = len(profit)
    if m == 0:
        return np.zeros(0, np.int64), np.zeros(7)
    if node_cap <= 0 or (np.min(watt) >= 0. and np.min(watt) > watt_cap):
        info = np.zeros(7)
        info[5] = m
        return np.zeros(m, np.int64), info
    # Costs may be negative because an online margin can be signed.
    scale_w = max(abs(watt_cap), 1.)
    scale_n = max(node_cap, 1)
    density = profit / np.maximum(node / scale_n + np.maximum(watt, 0.) / scale_w, 1.e-12)
    order = np.argsort(-density)
    ns, ws, vs = node[order], watt[order], profit[order]
    best_mask = np.zeros(m, np.int64)
    best = 0.
    legacy_value = 0.
    # Independent feasible incumbents prevent a poor search order from
    # discarding the existing sequential dispatch policy.
    for strategy in range(4):
        ranking = density.copy()
        if strategy == 0:
            ranking = legacy_rank.copy()
        elif strategy == 2:
            ranking = profit / node
        elif strategy == 3:
            ranking = profit.copy()
        greedy_order = np.argsort(-ranking)
        trial = np.zeros(m, np.int64)
        nn, ww, vv = 0, 0., 0.
        # Negative power costs can repair an initially negative residual cap.
        for phase in range(2):
            for z in range(m):
                j = greedy_order[z]
                if (watt[j] < 0.) != (phase == 0):
                    continue
                if nn + node[j] > node_cap:
                    continue
                if phase == 1 and ww + watt[j] > watt_cap + 1.e-7:
                    continue
                trial[j] = 1
                nn += node[j]
                ww += watt[j]
                vv += profit[j]
        if ww <= watt_cap + 1.e-7:
            if strategy == 0:
                legacy_value = vv
            if vv > best:
                best = vv
                best_mask = trial.copy()
    greedy_best = best
    if greedy_only:
        return best_mask, np.array([
            best, best, 0., legacy_value, best, float(m), greedy_best
        ])

    # Each nonnegative multiplier pair supplies a Lagrangian upper bound.
    # Its reduced-profit suffix makes every tree-node bound O(6), not O(m).
    aa = np.zeros(6)
    bb = np.zeros(6)
    slopes = np.array([0., .25, 1., 4., 16., 1.e6])
    suffix = np.zeros((6, m + 1))
    neg_suffix = np.zeros(m + 1)
    for j in range(m - 1, -1, -1):
        neg_suffix[j] = neg_suffix[j + 1] + min(ws[j], 0.)
    for d in range(6):
        a = 1. / scale_n
        b = slopes[d] / scale_w
        if d == 5:
            a, b = 0., 1. / scale_w
        costs = a * ns + b * ws
        budget = a * node_cap + b * watt_cap
        for j in range(m):
            if costs[j] <= 0.:
                budget -= costs[j]
        ratio = np.full(m, -1.)
        for j in range(m):
            if costs[j] > 0.:
                ratio[j] = vs[j] / costs[j]
        ids = np.argsort(-ratio)
        threshold = 0.
        for z in range(m):
            j = ids[z]
            if costs[j] <= 0.:
                continue
            if budget < costs[j]:
                threshold = max(ratio[j], 0.)
                break
            budget -= costs[j]
        aa[d], bb[d] = threshold * a, threshold * b
        for j in range(m - 1, -1, -1):
            suffix[d, j] = suffix[d, j + 1] + max(
                vs[j] - aa[d] * ns[j] - bb[d] * ws[j], 0.)
    root_upper = 1.e300
    for d in range(6):
        root_upper = min(root_upper, aa[d] * node_cap + bb[d] * watt_cap + suffix[d, 0])
    root_upper = max(root_upper, best)
    # DFS needs only O(m) live states. Keep the maximum bound of unexpanded
    # states so the certificate remains valid when computation is truncated.
    depths = np.empty(2 * m + 4, np.int64)
    nstack = np.empty(2 * m + 4, np.int64)
    wstack = np.empty(2 * m + 4)
    vstack = np.empty(2 * m + 4)
    masks = np.zeros((2 * m + 4, m), np.int64)
    bounds = np.empty(2 * m + 4)
    depths[0], nstack[0], wstack[0], vstack[0], bounds[0] = 0, 0, 0., 0., root_upper
    live, expanded = 1, 0
    while live > 0 and expanded < max_expansions:
        live -= 1
        depth, nn, ww, vv = depths[live], nstack[live], wstack[live], vstack[live]
        mask = masks[live].copy()
        bound = bounds[live]
        if bound <= best + 1.e-8:
            continue
        if nn > node_cap or ww + neg_suffix[depth] > watt_cap + 1.e-7:
            continue
        expanded += 1
        if ww <= watt_cap + 1.e-7 and vv > best:
            best = vv
            best_mask[:] = 0
            for j in range(m):
                best_mask[order[j]] = mask[j]
        if depth == m:
            continue
        # Include child is explored first; both children retain a valid bound.
        for take in range(2):
            n2 = nn + take * ns[depth]
            w2 = ww + take * ws[depth]
            v2 = vv + take * vs[depth]
            k = depth + 1
            if n2 > node_cap or w2 + neg_suffix[k] > watt_cap + 1.e-7:
                continue
            ub = 1.e300
            for d in range(6):
                ub = min(ub, v2 + aa[d] * (node_cap - n2)
                         + bb[d] * (watt_cap - w2) + suffix[d, k])
            if ub <= best + 1.e-8:
                continue
            depths[live], nstack[live], wstack[live], vstack[live] = k, n2, w2, v2
            masks[live] = mask
            masks[live, depth] = take
            bounds[live] = ub
            live += 1
    certificate = best
    for j in range(live):
        certificate = max(certificate, bounds[j])
    certificate = min(root_upper, certificate)
    if np.sum(best_mask) > 0:
        assert np.sum(best_mask * node) <= node_cap
        assert np.sum(best_mask * watt) <= watt_cap + 1.e-5
    info = np.array([best, max(best, certificate), float(expanded),
                     legacy_value, root_upper, float(m), greedy_best])
    return best_mask, info
