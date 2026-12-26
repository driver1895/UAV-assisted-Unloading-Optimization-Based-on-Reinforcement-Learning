"""Causal point and swept features. NumPy only. No gate geometry truth or simulator handle."""

import numpy as np
from ..dynamic.scene import CFG
from ..risk.belief import load_predictor
from ..risk.world import ROOT as PRIOR
from .packet import WIDTH

DEPTH = 0.285
HALF = np.array([1.115, 0.850]) - CFG.radius
STEPS = np.arange(5) / 4
LAG = 0.22


def travel(x, fractions=STEPS):
    """Invert the first-order forward servo on a nominal radius-expanded slab."""
    gap = x[:, 54, None].astype(float)
    v = x[:, 49, None].clip(0.05, 3)
    u = x[:, 55, None].clip(0.05, 3)
    distance = np.maximum(0.0, gap - CFG.radius + fractions * (DEPTH + 2 * CFG.radius))
    t = distance / np.maximum(1.5, v)
    for _ in range(5):
        decay = np.exp(-t / LAG)
        err = u * t + (v - u) * LAG * (1 - decay) - distance
        t = np.clip(t - err / (u + (v - u) * decay), 0.0, 2.4)
    return t


def projection(x, t):
    # Evaluate the previously frozen exposure-history quantile predictor at
    # each candidate time. Rebase all measurement ages, keeping absent rows zero.
    n, m = t.shape
    state = np.repeat(x[:, :47], m, axis=0)
    state[:, -1] = t.ravel()
    seq = state[:, 18:42].reshape(-1, 2, 4, 3)
    seq[..., 1] += np.where(seq[..., 2] > 0, t.reshape(-1, 1, 1), 0)
    q = load_predictor(PRIOR / "belief.npz").predict(state, state[:, 2:4])
    center = q.center.reshape(n, m, 2)
    width = q.width.reshape(n, m, 2)
    v = x[:, None, 50:52]
    cmd = x[:, None, 56:58]
    h = t[..., None]
    pos = x[:, None, 47:49] + cmd * h + (v - cmd) * LAG * (1 - np.exp(-h / LAG))
    delta = center - pos
    gap = HALF - abs(delta)
    return delta, width, gap


def features(x, window):
    if x.ndim != 2 or x.shape[1] != WIDTH or not np.isfinite(x).all() or not len(x):
        raise ValueError("one or more finite decision packets required")
    t = travel(x, STEPS if window else np.array([0.5]))
    delta, width, gap = projection(x, t)
    # The point ablation uses the middle only. The additional channels have
    # identical semantics; extrema over one point collapse to that point.
    middle = t.shape[1] // 2
    pessimistic = gap - width * 0.5
    k = np.arange(len(x))
    axis = np.arange(2)
    worst = gap.argmin(1)
    closest = delta[k[:, None], worst, axis]
    seq = x[:, 18:42].reshape(len(x), 2, 4, 3)
    dt = np.diff(seq[..., 1], axis=-1)
    good = (seq[..., 1:, 2] > 0) & (dt > 0)
    speeds = np.where(
        good, -np.diff(seq[..., 0], axis=-1) / np.maximum(dt, 0.05), 0
    ).clip(-3, 3)
    inc = np.where(good[..., 1:], -np.diff(speeds, axis=-1), 0.0)
    vel = x[:, 4:6]
    rel = x[:, 2:4] - x[:, 47:49]
    shared = [
        x[:, :46],
        x[:, 47:],
        rel,
        abs(rel),
        abs(vel),
        vel * rel,
        abs(x[:, 50:52] - vel),
        abs(x[:, 56:58] - vel),
        x[:, 47:49] * vel,
        speeds.reshape(len(x), -1),
        abs(inc).reshape(len(x), -1),
        t[:, middle],
        delta[:, middle],
        abs(delta[:, middle]),
        width[:, middle],
        gap[:, middle],
        pessimistic[:, middle],
    ]
    d = delta[:, middle]
    extra = [
        d * vel,
        d * x[:, 50:52],
        d * x[:, 56:58],
        d * d,
        width[:, middle] ** 2,
        t[:, middle] ** 2,
        np.linalg.norm(d, axis=1),
        gap.min(1),
        pessimistic.min(1),
        closest,
        delta[:, -1] - delta[:, 0],
        width.max(1),
        t[:, 0],
        t[:, -1],
    ]
    return np.column_stack(shared + extra).astype("f")


def design(x, window):
    if len(x) > 1024:
        return np.concatenate(
            [features(x[k : k + 1024], window) for k in range(0, len(x), 1024)]
        )
    return features(x, window)
