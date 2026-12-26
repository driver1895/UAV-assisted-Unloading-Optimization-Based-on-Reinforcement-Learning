"""Exogenous trajectories indexed by physics time. No analytic templates in the policy."""

import numpy as np
from ..dynamic.scene import HZ, HORIZON, STRIDE, START
from ..dynamic.repeat_world import RepeatedSensor
from functools import lru_cache
from ..braking.collect import world
from .spec import CONDITIONS, PANELS, VERSIONS

STEPS = HORIZON + STRIDE + 1
EXTENT = np.array([0.89, 1.06])


@lru_cache(maxsize=1)
def impulse():
    # A first-order filter shapes white noise into a colored acceleration
    # drive. Feeding it into a critically damped second-order system with
    # the same pole gives the causal impulse t² exp(-lambda t) / 2.
    t = np.arange(8 * HZ) / HZ
    h = t**2 * np.exp(-2.35 * t)
    return h / np.linalg.norm(h)


def random_acceleration(seed):
    """Independent colored drives per axis. Linear convolution, no circular wrap."""
    rng = np.random.default_rng([4901, int(seed)])
    h = impulse()
    noise = rng.normal(size=(STEPS + len(h) - 1, 2, 2))
    length = len(noise) + len(h) - 1
    spectrum = (
        np.fft.rfft(noise, n=length, axis=0) * np.fft.rfft(h, n=length)[:, None, None]
    )
    z = np.fft.irfft(spectrum, n=length, axis=0)[len(h) - 1 : len(noise)]
    return START[1:] + EXTENT * np.tanh(0.75 * z)


def stop_go(seed):
    """Random rest intervals and quintic point-to-point movements, no fixed period."""
    rng = np.random.default_rng([4902, int(seed)])
    out = np.empty((STEPS, 2, 2))
    for g in range(2):
        k = 0
        p = rng.uniform(-EXTENT, EXTENT)
        while k < STEPS:
            rest = int(rng.uniform(0.08, 0.82) * HZ)
            out[k : k + rest, g] = p
            k += rest
            q = rng.uniform(-EXTENT, EXTENT)
            # Quintic peak slope is 1.875. Limit peak speed on each axis.
            duration = max(0.52, 1.875 * np.max(abs(q - p)) / rng.uniform(1.0, 1.85))
            length = int(np.ceil(duration * HZ))
            t = np.arange(max(0, min(length, STEPS - k))) / length
            ramp = t**3 * (10 + t * (-15 + 6 * t))
            out[k : k + length, g] = p + ramp[:, None] * (q - p)
            k += length
            p = q
    return START[1:] + out


def locations(seed):
    rng = np.random.default_rng([4903, int(seed)])
    if rng.integers(2) == 0:
        return rng.uniform(4.35, 5.25), rng.uniform(9.65, 10.6)
    return rng.uniform(11.35, 12.05), rng.uniform(16.35, 16.95)


def build(job, index, *, fleet_type=RepeatedSensor):
    split, panel, version, seed, c = job
    if version not in VERSIONS or panel not in PANELS:
        raise ValueError("invalid study condition")
    regime, mode = CONDITIONS[c]
    b = world(
        (split, seed, mode, regime), index, fleet_type, archived=version == "legacy"
    )
    e = b.e
    for i, layout in enumerate(index):
        if panel in ("moved", "stress"):
            e.frame[i, :, 0] = locations(layout)
        if panel == "accel":
            e.path[i] = random_acceleration(layout)
        if panel == "stops":
            e.path[i] = stop_go(layout)
        if panel == "stress":
            first = int(layout) % 2
            e.path[i, :, first] = random_acceleration(layout)[:, first]
            e.path[i, :, 1 - first] = stop_go(layout)[:, 1 - first]
    if panel == "stress":
        e.stream[:] = 13
        e.service[:] = np.minimum(e.service + 9, 60)
    return b
