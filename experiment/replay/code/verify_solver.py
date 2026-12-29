"""Exhaustive oracle checks and a same-batch information-leak check."""
from pathlib import Path
import sys
import json
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
from batch_solver import solve_batch
from batch_simulator import simulate_batch


def exhaustive(n, w, v, cn, cw):
    best = 0.
    for mask in range(1 << len(v)):
        x = np.array([(mask >> i) & 1 for i in range(len(v))])
        if np.dot(x, n) <= cn and np.dot(x, w) <= cw + 1.e-8:
            best = max(best, np.dot(x, v))
    return best


def main():
    rng = np.random.default_rng(20261015)
    checked, max_error = 0, 0.
    for case in range(180):
        m = rng.integers(1, 11)
        n = rng.integers(1, 15, m)
        w = rng.normal(10, 17, m)
        v = rng.uniform(.01, 20, m)
        cn, cw = int(rng.integers(1, 50)), float(rng.normal(25, 20))
        true = exhaustive(n, w, v, cn, cw)
        x, info = solve_batch(n, w, v, cn, cw, v / n, 100000)
        max_error = max(max_error, abs(info[0] - true))
        assert abs(info[0] - true) < 1.e-7, (case, info, true)
        assert info[1] >= true - 1.e-7
        assert abs(info[1] - info[0]) < 1.e-7
        for budget in (1, 4, 16):
            x, info = solve_batch(n, w, v, cn, cw, v / n, budget)
            assert info[0] <= true + 1.e-7 <= info[1] + 2.e-7
            if x.sum():
                assert np.dot(x, n) <= cn and np.dot(x, w) <= cw + 1.e-7
            checked += 1
    m = 20
    arrival = np.zeros(m)
    runtime = np.full(m, 40.)
    limits = np.full(m, 60.)
    nodes = np.arange(1, m + 1, dtype=np.int64)
    mean = nodes.astype(float) * 100.
    offsets = np.arange(m, dtype=np.int64)
    lengths = np.ones(m, np.int64)
    flags = np.zeros(m, np.int64)
    first_batch = []
    for multiplier in (1., 8.):
        result = simulate_batch(arrival, runtime, limits, nodes, mean, mean,
            flags, offsets, lengths, mean.astype(np.float32) * multiplier,
            1, 100, 8000., .02, 2., 86400., 0., rank_runtime=runtime,
            objective=6, adaptive=False, initial_price=50., exposure_mode=1)
        first_batch.append(result[0] == 0.)
    assert np.array_equal(*first_batch)
    output = {"exhaustive_instances": 180, "bounded_search_checks": checked,
              "maximum_objective_error": max_error,
              "same_batch_hidden_power_invariance": True,
              "tested_final_objective": 6, "tested_innovation_exposure": True}
    dest = Path(__file__).resolve().parents[1] / "results" / "solver_unit_audit.json"
    dest.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(output, flush=True)


if __name__ == "__main__":
    main()
