"""Sensor evidence and delayed-label filtering with no family or boundary at inference."""

import numpy as np
import torch
from torch import nn
from ..approach.encoding import logit, sigmoid
from .online import grid, BATCH
from .spec import ROOT
from .risk import normalize

OUT = ROOT / "drift"
WEIGHT = OUT / "motion.pt"
LOCK = OUT / "lock.json"
CANDIDATES = tuple((d, t) for d in (96, 256) for t in (0.25, 0.50, 1.0))


def motion_features(x):
    """A single gate-one packet per flight. No flight position or raw clock."""
    if (
        x.ndim != 2
        or x.shape[1] != 66
        or not np.isfinite(x).all()
        or np.any(x[:, 58:60])
    ):
        raise ValueError("pre-command measurement history only")
    h = x[:, 18:42].reshape(len(x), 2, 4, 3)
    a = h[:, :, :, 0]
    age = h[:, :, :, 1]
    ok = h[:, :, :, 2] > 0
    step = ok[:, :, 1:] & ok[:, :, :-1]
    dt = np.maximum(0.05, np.diff(age, axis=-1))
    v = np.where(step, -np.diff(a, axis=-1) / dt, 0).clip(-4, 4)
    both = step[:, :, 1:] & step[:, :, :-1]
    diff = np.where(both, np.diff(v, axis=2), 0)
    turn = both & (v[:, :, :-1] * v[:, :, 1:] < 0)
    out = [
        abs(a),
        ok,
        abs(v),
        v * a[:, :, :3],
        abs(diff),
        turn,
        h[:, :, :, 2],
        np.where(step, dt, 0),
        np.where(step, abs(v) < 0.12, False),
        abs(x[:, 4:6]),
        abs(x[:, 8:10]),
        x[:, 10:12],
        abs(x[:, 2:4] - x[:, 6:8]),
        x[:, 12:14],
        x[:, 14:16].clip(0, 4),
        x[:, 16:18],
    ]
    return np.column_stack([q.reshape(len(x), -1) for q in out]).astype("f")


def classifier(dim):
    return nn.Sequential(
        nn.Linear(dim, 64),
        nn.SiLU(),
        nn.Dropout(0.08),
        nn.Linear(64, 32),
        nn.SiLU(),
        nn.Linear(32, 4),
    )


class Evidence:
    def __init__(self, pack):
        self.pack = pack
        self.net = classifier(len(pack["mu"]))
        self.net.load_state_dict(pack["net"])
        self.net.eval()
        self.centers = pack["centers"].numpy()

    @torch.no_grad()
    def __call__(self, x1, fired):
        if fired.shape != (len(x1),) or fired.dtype != bool:
            raise ValueError("one first-gate mask per flight")
        q = np.full((len(x1), 4), 0.25)
        if fired.any():
            z = normalize(motion_features(x1[fired]), self.pack)
            q[fired] = self.net(z).softmax(1).numpy()
        return q


def kernel(centers):
    v, _ = grid()
    d = (centers[:, None] - v[None, :, 0]) / 0.32
    support = np.exp(-0.5 * d * d)
    return support / support.mean(0)


def observation_weight(scores, K, exponent):
    if (
        scores.ndim != 2
        or scores.shape[1] != 4
        or not np.allclose(scores.sum(1), 1.0, atol=1e-5)
        or (scores < 0).any()
    ):
        raise ValueError("invalid evidence")
    return np.power(np.clip(scores @ K, 0.025, 4), exponent)


def revise(start, evidence, hazard, prior):
    """Normalized filtering. The hazard is per flight, unrelated to batch offset."""
    records = np.empty_like(evidence)
    w = start
    for i, e in enumerate(evidence):
        w = ((1 - hazard) * w + hazard * prior) * e
        w = w / w.sum()
        records[i] = w
    return records


def label_weight(static, feedback):
    if feedback.shape != static.shape or not np.isin(feedback, (-1, 0, 1)).all():
        raise ValueError("invalid delayed labels")
    v, _ = grid()
    h = logit(static)
    z = (
        h[:, :, None]
        + v[:, 0]
        + (1 + h[:, :, None]) * v[:, 1]
        + np.array([-0.5, 0.5])[None, :, None] * v[:, 2]
    )
    score = np.where(
        feedback[:, :, None] >= 0, feedback[:, :, None] * z - np.logaddexp(0, z), 0.0
    )
    return np.exp(0.85 * score.sum(1))


class Delayed:
    """Production-compatible API. No evidence from gate 2 or later flights in a forecast."""

    def __init__(self, centers, duration, exponent, use_labels=True):
        if duration <= 1 or not 0 <= exponent <= 1:
            raise ValueError("invalid evidence parameters")
        self.v, self.prior = grid()
        self.weight = self.prior.copy()
        self.K = kernel(centers)
        self.hazard = 1.0 / duration
        self.exponent = exponent
        self.use_labels = use_labels
        self.pending = []

    def enter(self, q):
        if len(self.pending) >= BATCH:
            raise RuntimeError("finish block before next flight")
        force = observation_weight(np.array([q]), self.K, self.exponent)[0]
        w = self.weight if not self.pending else self.pending[-1][1]
        w = revise(w, force[None], self.hazard, self.prior)[0]
        self.pending.append((force, w))
        return w @ self.v

    @staticmethod
    def estimate(p, g, coeff):
        if g not in (0, 1) or not np.isfinite(p) or p < 0 or p > 1:
            raise ValueError("invalid gate or prior")
        h = logit(p)
        return sigmoid(h + coeff[0] + (1 + h) * coeff[1] + (g - 0.5) * coeff[2])

    def finish(self, static, feedback):
        if (
            len(self.pending) != BATCH
            or static.shape != (BATCH, 2)
            or not np.isfinite(static).all()
            or np.any((static < 0) | (static > 1))
        ):
            raise ValueError("incomplete or invalid block")
        evidence = np.stack([a[0] for a in self.pending])
        if self.use_labels:
            evidence *= label_weight(static, feedback)
        self.weight = revise(self.weight, evidence, self.hazard, self.prior)[-1]
        self.pending.clear()


def replay(p, q, y, centers, duration, exponent, use_labels=True):
    """Vectorized likelihoods. The current block's forecasts are sealed before label updates."""
    if (
        len(p) % BATCH
        or p.shape != (len(q), 2)
        or not np.isfinite(p).all()
        or ((p < 0) | (p > 1)).any()
    ):
        raise ValueError("invalid sequence")
    state = Delayed(centers, duration, exponent, use_labels)
    w = state.weight
    evidence = observation_weight(q, state.K, exponent)
    out = np.empty_like(p, dtype=float)
    for i in range(0, len(p), BATCH):
        k = slice(i, i + BATCH)
        weight = revise(w, evidence[k], state.hazard, state.prior)
        coeff = weight @ state.v
        h = logit(p[k])
        out[k] = sigmoid(
            h
            + coeff[:, 0:1]
            + (1.0 + h) * coeff[:, 1:2]
            + np.array([-0.5, 0.5]) * coeff[:, 2:3]
        )
        if use_labels:
            w = revise(
                w, evidence[k] * label_weight(p[k], y[k]), state.hazard, state.prior
            )[-1]
        else:
            w = weight[-1]
    return out
