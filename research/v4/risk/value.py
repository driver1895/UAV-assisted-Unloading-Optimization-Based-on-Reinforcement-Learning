"""Discrete return distributions and the two-event policy. NumPy inference."""

from functools import lru_cache
import numpy as np

from .motion import K, STATE

ATOMS = np.r_[np.linspace(0, 0.1, 5), np.linspace(1.1, 1.6, 21)]
TAIL = 0.20
LEARNED = ("mean", "risk", "blind", "rule")


def distribution(loss):
    """Linear projection with exact expected loss on the bounded support."""
    x = np.asarray(loss)
    if np.any((x < 0) | (x > 1.6)) or not np.isfinite(x).all():
        raise ValueError("invalid loss")
    upper = np.searchsorted(ATOMS, x).clip(1, len(ATOMS) - 1)
    low = upper - 1
    q = (x - ATOMS[low]) / (ATOMS[upper] - ATOMS[low])
    z = np.eye(len(ATOMS), dtype=np.float32)
    return ((1 - q[..., None]) * z[low] + q[..., None] * z[upper]).astype(np.float32)


def scores(prob, fraction=TAIL):
    if not 0 < fraction <= 1:
        raise ValueError("tail mass")
    rev = prob[..., ::-1]
    # Include only the required part of the atom at the cutoff.
    mass = np.minimum(np.cumsum(rev, axis=-1, dtype=float), fraction)
    part = np.diff(mass, axis=-1, prepend=0.0)
    return prob @ ATOMS, (part @ ATOMS[::-1]) / fraction


def criterion(prob, risk):
    mean, tail = scores(prob)
    return (1.0 - risk) * mean + risk * tail


class Law:
    def __init__(self, weights):
        self.mu = weights["mu"]
        self.sd = weights["sd"]
        self.layers = [(weights[f"w{j}"], weights[f"b{j}"]) for j in range(3)]
        if self.mu.size not in (STATE, STATE - 4) or not (self.sd > 0).all():
            raise ValueError("bad value model")

    def predict(self, x):
        y = ((x[:, : len(self.mu)] - self.mu) / self.sd).clip(-5, 5)
        for j, (w, b) in enumerate(self.layers):
            y = y @ w + b[:, None, :]
            if j < 2:
                y = np.tanh(y)
        logits = y.reshape(len(y), len(x), K, len(ATOMS)).astype(float)
        p = np.exp(logits - logits.max(-1, keepdims=True))
        return (p / p.sum(-1, keepdims=True)).mean(0)


@lru_cache(maxsize=12)
def load(path):
    with np.load(path, allow_pickle=False) as f:
        return Law(dict(f))


def model_name(label, stage):
    if stage == 1 and label == "mean":
        label = (
            "risk"  # identical second-stage outcome law, different choice functional
        )
    return f"law_{label}_{stage}.npz"


def select(root, label, stage, state):
    if label == "rule":
        return np.where(state[:, -3] + state[:, -1] > 1.2, 3, 1)
    prob = load(root / model_name(label, stage)).predict(state)
    return criterion(prob, 0.0 if label == "mean" else 0.5).argmin(1)


class Router:
    def __init__(self, root, size):
        self.root = root
        self.size = size

    def choose(self, j, k, state):
        out = np.full(len(k), -1, int)
        for i, label in enumerate(LEARNED):
            take = (k // self.size) == i
            if take.any():
                out[take] = select(self.root, label, j, state[take])
        return out
