"""Aperture-agnostic finite-difference alternative to the old harmonic predictor."""

import numpy as np
from .forecast import HALF, LAG, travel
from .packet import WIDTH


def history_features(x):
    if x.ndim != 2 or x.shape[1] != WIDTH or not len(x) or not np.isfinite(x).all():
        raise ValueError("invalid exposure packet")
    # Deliberately skip the old target, velocity bank, slope, periodic-model
    # variance and the quantile network. Never use exposure times in world time.
    seq = x[:, 18:42].reshape(len(x), 2, 4, 3).astype(float)
    z, age, q = np.moveaxis(seq, -1, 0)
    dt = np.diff(age, axis=-1)
    good = (q[..., :-1] > 0) & (q[..., 1:] > 0) & (dt >= 0.049)
    velocity = np.where(good, -np.diff(z, axis=-1) / np.maximum(dt, 0.049), 0).clip(
        -3, 3
    )
    connected = good[..., 1:] & good[..., :-1]
    dv = -np.diff(velocity, axis=-1)
    acc = np.where(
        connected, 2 * dv / np.maximum(dt[..., 1:] + dt[..., :-1], 0.1), 0
    ).clip(-8, 8)
    residual = np.where(connected, dv * dt[..., :-1], 0)
    # Use a local velocity with an exponential decay instead of assuming the
    # currently observed direction will persist for the full blind horizon.
    weight = good * dt.clip(0, 0.65) * np.exp(-age[..., :-1] / 0.55)
    slope = (velocity * weight).sum(-1) / weight.sum(-1).clip(0.04)
    t = travel(x)
    h = t[..., None]
    blind = h + age[:, None, :, 0]
    estimated = z[:, None, :, 0] + slope[:, None, :] * (0.72 * -np.expm1(-blind / 0.72))
    cmd = x[:, None, 56:58]
    v = x[:, None, 50:52]
    location = x[:, None, 47:49] + cmd * h + (v - cmd) * LAG * (-np.expm1(-h / LAG))
    delta = estimated - location
    gap = HALF - abs(delta)
    # Symmetric features let opposite approaches share statistical strength.
    sign = np.where(z[:, :, 0] < 0, -1, 1)
    features = [
        x[:, :2],
        x[:, 12:18],
        x[:, 18:46],
        x[:, 47:],
        velocity * sign[..., None],
        abs(velocity),
        acc * sign[..., None],
        abs(acc),
        abs(residual),
        abs(residual).max(-1),
        slope * sign,
        abs(slope),
        np.linalg.norm(velocity, axis=1),
        np.linalg.norm(acc, axis=1),
        velocity[..., :-1] * velocity[..., 1:],
        z[:, :, 0] - x[:, 47:49],
        abs(z[:, :, 0] - x[:, 47:49]),
        t[:, [0, 2, 4]],
        blind[:, 2],
        delta[:, [0, 2, 4]] * sign[:, None, :],
        gap[:, [0, 2, 4]],
        gap.min(1),
        (delta[:, -1] - delta[:, 0]) * sign,
        delta[:, 2] * slope,
        delta[:, 2] * v[:, 0],
        delta[:, 2] * cmd[:, 0],
        x[:, 47:49] * sign,
        x[:, 50:52] * sign,
        x[:, 56:58] * sign,
        np.linalg.norm(delta, axis=2).max(-1),
    ]
    return np.column_stack([p.reshape(len(x), -1) for p in features]).astype("f")
