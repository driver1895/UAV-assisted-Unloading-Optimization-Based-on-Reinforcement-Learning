"""Calibrated two-event policies. Each head estimates P(fail), P(fast | fail)."""

from functools import lru_cache
import numpy as np
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "results45"


def strata(speed, edges):
    return np.searchsorted(edges, np.linalg.norm(speed, axis=1))


OPTIONS = {"greedy": 0.0, "tight": 0.01, "medium": 0.03, "loose": 0.06}


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -35, 35)))


def logit(p):
    p = p.clip(1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def inputs(x, scale, edges):
    # features(): track velocity at indices 28:30. Widths ordered lo_y,z hi_y,z.
    k = strata(x[:, 28:30], edges)
    y = x.copy()
    y[:, -4:] *= np.tile(scale[1 + k], 2)
    return y


def choose(p, margin):
    if (
        not 0 <= margin <= 1
        or not np.isfinite(p).all()
        or not ((p >= 0) & (p <= 1)).all()
    ):
        raise ValueError("invalid failure tolerance or probability")
    failure = p[..., 0]
    harm = failure * p[..., 1]
    feasible = failure <= failure.min(1, keepdims=True) + margin
    return np.where(feasible, harm, np.inf).argmin(1)


def predict(net, x):
    v = inputs(x, net["scale"], net["edges"])
    z = ((v - net["mu"]) / net["sd"]).clip(-5, 5)
    for i in range(3):
        z = z @ net[f"w{i}"] + net[f"b{i}"][:, None, :]
        if i < 2:
            z = np.tanh(z)
    raw = sigmoid(z.astype(float)).mean(0).reshape(len(x), -1, 2)
    return raw, sigmoid(logit(raw) * net["slope"] + net["intercept"])


@lru_cache(None)
def policy(label, stage):
    if label not in OPTIONS or stage not in (0, 1):
        raise ValueError("unknown policy")
    with np.load(OUT / ("second.npz" if stage else label + ".npz")) as f:
        return dict(f)
