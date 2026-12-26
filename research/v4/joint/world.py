"""4.9C physics. Only exogenous paths, static aperture positions and service change."""

import numpy as np
from ..conditional.world import fleet as original
from ..dynamic.scene import START, HZ
from ..window.world import STEPS, EXTENT


def mixture(key):
    rng = np.random.default_rng([49041, int(key)])
    t = np.arange(6 * HZ) / HZ
    pole = rng.uniform(1.45, 3.7, (2, 2))
    h = t[:, None, None] ** 2 * np.exp(-t[:, None, None] * pole)
    h /= np.linalg.norm(h, axis=0)
    z = rng.standard_normal((STEPS + len(t) - 1, 2, 2))
    length = len(z) + len(t) - 1

    def fft(x):
        return np.fft.rfft(x, n=length, axis=0)

    field = np.fft.irfft(fft(z) * fft(h), n=length, axis=0)[len(t) - 1 : len(z)]
    pos = START[1:] + EXTENT * np.tanh(
        rng.uniform(0.52, 0.94, (2, 2)) * field + rng.uniform(-0.28, 0.28, (2, 2))
    )
    x = rng.uniform(4.7, 10.8)
    return pos, (x, x + rng.uniform(5.0, 6.55)), int(rng.integers(-6, 11))


def spline(key):
    """C2 cubic B-spline with bounded control points, offset and correlated increments."""
    rng = np.random.default_rng([49042, int(key)])
    dt = rng.uniform(0.43, 0.95)
    u = np.arange(STEPS) / (HZ * dt)
    j = u.astype(int)
    r = u - j
    weight = (
        np.stack(
            (
                (1 - r) ** 3,
                3 * r**3 - 6 * r * r + 4,
                -3 * r**3 + 3 * r * r + 3 * r + 1,
                r**3,
            ),
            1,
        )
        / 6
    )
    points = rng.standard_normal((j[-1] + 4, 2, 2))
    drift = rng.uniform(-0.72, 0.72, (2, 2))
    for i in range(1, len(points)):
        points[i] = 0.54 * points[i - 1] + 0.84 * points[i]
    control = np.tanh(1.04 * points + drift) * EXTENT
    return START[1:] + np.einsum(
        "ij,ijga->iga", weight, control[j[:, None] + np.arange(4)]
    )


def fleet(keys, panels, conditions, engine="native"):
    kinds = np.broadcast_to(panels, np.shape(keys))
    extra = np.isin(kinds, ["mix", "spline"])
    e = original(keys, np.where(extra, "id", kinds), conditions, engine)
    for i in np.flatnonzero(extra):
        if kinds[i] == "mix":
            path, where, offset = mixture(keys[i])
            e.frame[i, :, 0] = where
            e.path[i] = path
            e.service[i] = np.clip(e.service[i] + offset, 20, 60)
        else:
            e.path[i] = spline(keys[i])
    return e
