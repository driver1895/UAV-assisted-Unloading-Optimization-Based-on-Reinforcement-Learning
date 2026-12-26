"""Held-out exogenous motion. Only the simulator constructs these paths."""

from functools import lru_cache
import numpy as np
from ..dynamic.scene import START, HZ
from .world import EXTENT, STEPS

WARMUP = 5 * HZ
N = WARMUP + STEPS


def levels(rng, low, high):
    durations = rng.integers(
        round(low * HZ), round(high * HZ) + 1, size=N // round(low * HZ) + 1
    )
    return np.repeat(rng.uniform(-1.0, 1.0, len(durations)), durations)[:N]


def filtered(signal, kernel):
    return np.convolve(signal, kernel, "full")[:N]


def decay(tau):
    alpha = np.exp(-1 / (HZ * tau))
    return (1 - alpha) * alpha ** np.arange(N)


def turn(seed):
    """Randomly steered planar drive with a slowly restoring position field."""
    rng = np.random.default_rng([4931, int(seed)])
    out = np.empty((N, 2, 2))
    for g in range(2):
        rate = filtered(2.8 * levels(rng, 0.22, 1.24), decay(0.19))
        heading = rng.uniform(-np.pi, np.pi) + np.cumsum(rate) / HZ
        speed = filtered(1.24 + 0.61 * levels(rng, 0.31, 0.97), decay(0.18))
        for axis, unit in enumerate((np.cos(heading), np.sin(heading))):
            out[:, g, axis] = 1.05 * filtered(unit * speed, decay(1.05))
    return START[1:] + EXTENT * np.tanh(out[WARMUP:] / EXTENT)


@lru_cache(maxsize=1)
def response():
    # Impulse response of semi-implicit 200 Hz integration of a feedback
    # acceleration law. Exact discrete recurrence, no periodic forcing.
    p, v = 0.0, 0.0
    values = []
    for i in range(N):
        v += ((i == 0) - 2.2 * v - 3.6 * p) / HZ
        p += v / HZ
        values.append(p)
    return np.array(values)


def impulse(seed):
    """Random piecewise acceleration pushes against damping and a soft centering spring."""
    rng = np.random.default_rng([4932, int(seed)])
    out = np.empty((N, 2, 2))
    for g in range(2):
        for axis in range(2):
            drive = 5.8 * levels(rng, 0.14, 0.68)
            out[:, g, axis] = filtered(drive, response())
    return START[1:] + EXTENT * np.tanh(out[WARMUP:] / EXTENT)


def apply(e, panel, index):
    for i, layout in enumerate(index):
        if panel == "turn":
            e.path[i] = turn(layout)
        elif panel == "impulse":
            e.path[i] = impulse(layout)
        elif panel == "shift":
            g = int(layout) % 2
            e.path[i, :, g] = turn(layout)[:, g]
            e.path[i, :, 1 - g] = impulse(layout)[:, 1 - g]
        else:
            raise ValueError(panel)
    if panel == "shift":
        e.stream[:] = 13
        e.service[:] = np.minimum(e.service + 9, 60)
