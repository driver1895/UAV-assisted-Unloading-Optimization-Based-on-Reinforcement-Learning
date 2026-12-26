"""Time-aware local history features. All times are relative to the estimated crossing."""

import numpy as np
from ..intervention.model import design


def temporal(x):
    """Motion cues available from the last four delivered measurements of each axis."""
    if x.ndim != 2 or x.shape[1] != 139 or not np.isfinite(x).all():
        raise ValueError("expected 139 finite features")
    seq = x[:, 45:69].reshape(-1, 2, 4, 3).astype(float)
    z, t, q = np.moveaxis(seq, -1, 0)
    gaps = np.diff(t, axis=-1)
    ok = (q[:, :, :-1] > 0) & (q[:, :, 1:] > 0) & (gaps >= 0.049)
    dt = np.where(ok, gaps, 1.0)
    velocity = np.where(ok, -np.diff(z, axis=-1) / dt, 0.0).clip(-3, 3)
    adjacent = ok[:, :, 1:] & ok[:, :, :-1]
    span = (dt[:, :, 1:] + dt[:, :, :-1]) * 0.5
    acc = np.where(adjacent, -np.diff(velocity, axis=-1) / span, 0.0).clip(-6, 6)
    # Innovation relative to constant velocity or a slowly oscillating aperture.
    innovation = np.where(adjacent, -np.diff(velocity, axis=-1) * dt[:, :, :-1], 0.0)
    harmonic = np.where(adjacent, acc + z[:, :, 1:3], 0.0)
    sign = np.where(x[:, 28:30] < 0, -1.0, 1.0)[:, :, None]
    mag = np.abs(velocity)
    # A minimum angular rate needed to explain displacement over the observed baseline.
    a = np.array([0.90, 1.04])[None, :, None]
    amp = np.maximum(a, np.abs(z[:, :, :-1]) - 0.18)
    energy = np.sqrt(
        (velocity / amp) ** 2 + ((z[:, :, 1:] + z[:, :, :-1]) / (2 * amp)) ** 2
    )
    energy = np.where(ok, energy, 0.0)
    parts = [
        q,
        z * sign,
        np.where(q > 0, t, 0),
        np.where(ok, dt, 0),
        velocity * sign,
        mag,
        acc * sign,
        abs(acc),
        abs(innovation),
        harmonic * sign,
        abs(harmonic),
        energy,
        np.maximum(mag - np.array([1.02, 1.41])[None, :, None], 0),
        np.where(adjacent, (velocity[:, :, 1:] * velocity[:, :, :-1]), 0),
        np.maximum(0.0, abs(harmonic) - 0.5),
        (acc * velocity[:, :, :2]),
        np.linalg.norm(velocity, axis=1),
        np.sum(velocity[:, :, :-1] * velocity[:, :, 1:], axis=1),
        np.sum(np.abs(innovation), axis=1),
        np.max(energy, axis=-1),
        np.max(abs(harmonic), axis=-1),
    ]
    return np.column_stack([p.reshape(len(x), -1) for p in parts]).astype("f")


def orientation(x):
    """Use vertical velocity for the common coordinate frame, including a deterministic tie."""
    return np.where(x[:, 29] < 0, -1.0, 1.0).astype("f")


def canonical(x, full=True):
    """Make upward and downward corrections share data, keeping true vertical asymmetries."""
    sign = orientation(x)
    v = x[:, 5] * 2.5
    u = x[:, 44]
    dz = x[:, 74]
    eta = x[:, 23] * 3
    signed = (
        np.column_stack(
            (
                x[:, 2],
                x[:, 27],
                x[:, 29],
                x[:, 35],
                x[:, 37],
                x[:, 41],
                dz,
                x[:, 78],
                x[:, 80],
                x[:, 82],
                v,
                u,
                u - v,
                dz - v * eta,
                dz - u * eta,
                dz - x[:, 35],
                dz - x[:, 41],
                x[:, 35] - x[:, 27],
                x[:, 85],
                x[:, 37] - x[:, 29],
            )
        )
        * sign[:, None]
    )
    z = [
        design(x, True),
        signed,
        sign,
        x[:, 9],
        x[:, 16],
        x[:, 69:73],
        x[:, 38:40],
        x[:, 112:115],
    ]
    if full:
        z.append(temporal(x))
    return np.column_stack(z).astype("f")


MIRROR = np.array([0, 2, 1, 3, 5, 4])


def align(x, y):
    """Involution between canonical and aircraft action order."""
    if len(x) != len(y) or y.shape[1] != 6:
        raise ValueError("invalid action axis")
    out = y.copy()
    reverse = orientation(x) < 0
    out[reverse] = y[reverse][:, MIRROR]
    return out


def forward(net, x, individual=False):
    z = ((x - net["mu"]) / net["sd"]).clip(-5, 5)
    for j in range(3):
        z = z @ net["w" + str(j)] + net["b" + str(j)][:, None, :]
        if j != 2:
            z = z / (1 + np.exp(-np.clip(z, -35, 35)))
    return z if individual else z.mean(0)


def predict(net, x, individual=False):
    # Bound peak working memory when evaluating tens of thousands of held-out tasks.
    if not len(x):
        shape = (0, net["b2"].shape[1])
        return np.empty((len(net["b2"]), *shape) if individual else shape)
    return np.concatenate(
        [forward(net, x[i : i + 2048], individual) for i in range(0, len(x), 2048)],
        axis=int(individual),
    )


def sigmoid(v):
    return 1 / (1 + np.exp(-np.clip(v, -35, 35)))


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p) - np.log1p(-p)
