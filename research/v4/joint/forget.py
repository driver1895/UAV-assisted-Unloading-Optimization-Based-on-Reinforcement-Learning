"""Discount stale calibration on public two-sample shifts. Sensor evidence never picks a sign."""

import numpy as np
from .spec import ROOT

OUT = ROOT / "forget"
LOCK = OUT / "lock.json"
WINDOWS = (4, 8, 16, 32)
HISTORY = 64


def observation(q, static_1):
    if (
        q.shape != (*static_1.shape, 4)
        or not np.isfinite(q).all()
        or not np.allclose(q.sum(-1), 1.0, atol=1e-5)
        or (q < 0).any()
    ):
        raise ValueError("invalid first-gate motion evidence")
    if not (np.isfinite(static_1) & (static_1 >= 0) & (static_1 <= 1)).all():
        raise ValueError("invalid static probability")
    return np.concatenate([q, static_1[..., None]], axis=-1)


def whitening(x):
    z = x.reshape(-1, x.shape[-1])
    values, vectors = np.linalg.eigh(np.cov(z.T))
    return vectors / np.sqrt(values + 0.0025)


def score(x, transform, horizons=WINDOWS):
    """At time t, compare a short window ending at t with strictly older measurements."""
    if x.ndim != 3 or x.shape[2] != 5 or transform.shape != (5, 5):
        raise ValueError("expected session,flight,signal")
    z = x @ transform
    prefix = np.concatenate((np.zeros_like(z[:, :1]), np.cumsum(z, axis=1)), 1)
    out = np.zeros(x.shape[:2])
    end = np.arange(1, x.shape[1] + 1)
    for w in horizons:
        cut = np.maximum(0, end - w)
        start = np.maximum(0, cut - HISTORY)
        n = cut - start
        recent = (prefix[:, end] - prefix[:, cut]) / w
        past = (prefix[:, cut] - prefix[:, start]) / np.maximum(n, 1)[None, :, None]
        stat = np.linalg.norm(recent - past, axis=2) * np.sqrt(n * w / (n + w))
        out = np.maximum(out, np.where(n >= 16, stat, 0.0))
    return out


def attenuation(stat, threshold):
    return 1.0 / (1.0 + np.exp(-3.0 * (stat - threshold)))


def correct(static, filtered, weight):
    if (
        static.shape != filtered.shape
        or weight.shape != static.shape[:-1]
        or not (np.isfinite(weight) & (weight >= 0) & (weight <= 1)).all()
    ):
        raise ValueError("incompatible forecasts")
    return filtered + weight[..., None] * (static - filtered)


class Detector:
    """Online equivalent of score(). Only gate one can append a record for this mission."""

    def __init__(self, transform, threshold):
        from collections import deque

        self.recent = deque(maxlen=HISTORY + max(WINDOWS))
        self.transform = transform
        self.threshold = threshold

    def enter(self, q, static_1):
        z = observation(np.asarray(q), np.asarray(static_1))
        self.recent.append(z)
        stat = score(np.asarray(self.recent)[None], self.transform)[0, -1]
        return float(attenuation(stat, self.threshold))
