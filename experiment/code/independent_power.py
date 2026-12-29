"""Independent job-wise reconstruction on the global 20-second monitor grid."""
import numpy as np
from numba import njit


@njit(cache=True)
def grid_power(starts, runtime, nodes, offset, length, power, replay_mode):
    count = int(np.max(starts + runtime) / 20) + 2
    total = np.zeros(count, dtype=np.float64)
    occupancy = np.zeros(count, dtype=np.int32)
    for j in range(len(starts)):
        begin = int(np.ceil(starts[j] / 20))
        end = int(np.ceil((starts[j] + runtime[j]) / 20))
        for k in range(begin, end):
            elapsed = k * 20 - starts[j]
            if replay_mode == 0:
                position = int(elapsed / runtime[j] * length[j])
            else:
                position = int(elapsed / 20)
            position = max(0, min(position, length[j] - 1))
            total[k] += power[offset[j] + position]
            occupancy[k] += nodes[j]
    return total, occupancy


@njit(cache=True)
def reconstruct_grid(starts, runtime, nodes, offset, length, power, cap, boundary, last_arrival, replay_mode):
    total, occupancy = grid_power(starts, runtime, nodes, offset, length, power, replay_mode)
    counters = np.zeros((3, 2))
    for k in range(len(total)):
        t = k * 20
        r = 0 if t < boundary else (1 if t <= last_arrival else 2)
        if occupancy[k] > 0:
            counters[r, 0] += 1
            counters[r, 1] += int(total[k] > cap)
    return counters, np.max(total), np.max(occupancy)
