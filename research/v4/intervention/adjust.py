"""Vertical action library. Operates only on velocity commands."""

import numpy as np
from .features import brake


def combine(cmd, active, slower, sign, elapsed):
    v = brake(cmd, active & slower)
    u = active & (sign != 0) & (elapsed >= 0) & (elapsed < 0.5)
    gain = np.clip((0.5 - elapsed[u]) / 0.15, 0, 1)
    v[u, 2] = np.clip(cmd[u, 2] + sign[u] * 0.8 * gain, -1.75, 1.75)
    return v
