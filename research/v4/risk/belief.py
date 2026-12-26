"""Flight-side features for time-dependent aperture quantiles. NumPy only."""

from dataclasses import dataclass
from functools import lru_cache
import numpy as np

from ..dynamic.env import BODY
from ..dynamic.scene import GOAL

LIMIT = 2.4
HISTORY = 4
WIDTH = 2 * HISTORY * 3 + 2 * 9 + 5
LEVELS = np.array([0.05, 0.5, 0.95])


class Memory:
    """Four exposure-stamped measurements per axis, reset on a plane change."""

    def __init__(self, n):
        self.records = np.zeros((n, 2, HISTORY, 3))
        self.plane = np.full(n, -30.0)
        self.last = np.full((n, 2), -1.0)
        self.quality = np.zeros((n, 4))

    def observe(self, o, image):
        plane = o.xyz[:, 0] + o.dist
        known = o.known & o.active
        change = known & (abs(plane - self.plane) > 0.4)
        self.records[change] = 0
        self.last[change] = -1
        self.quality[change] = 0
        self.plane[known] = plane[known]
        stamp = o.time[:, None] - o.track_age
        i, j = np.nonzero(o.active[:, None] & o.available & (stamp > self.last + 1e-6))
        if len(i):
            self.records[i, j, 1:] = self.records[i, j, :-1]
            self.records[i, j, 0, 0] = o.center[i, j] - GOAL[1:][j]
            self.records[i, j, 0, 1] = stamp[i, j]
            self.records[i, j, 0, 2] = o.quality[i, j] / 2
            self.last[i, j] = stamp[i, j]
        k = np.flatnonzero(known & o.fresh)
        if len(k):
            pos = image.pose[k]
            end = image.end[k]
            proj = BODY @ pos[:, 6:15].reshape(-1, 3, 3)[:, 0, :].T
            d = plane[k] - pos[:, 0]
            residual = end * proj.T - d[:, None]
            support = image.hit[k] & (abs(residual) <= (0.03 + 0.01 * d[:, None]))
            count = support.sum(1)
            rms = np.sqrt((support * residual**2).sum(1) / np.maximum(1, count))
            self.quality[k] = np.column_stack(
                ((end == 0).mean(1), support.mean(1), rms, d)
            )

    def encode(self, o, k, query):
        """query is a time offset estimated on board, never actual future passage time."""
        remaining = np.asarray(query).clip(0, LIMIT)
        seq = self.records[k].copy()
        seq[:, :, :, 1] = np.where(
            seq[:, :, :, 2] > 0,
            (o.time[k] + remaining)[:, None, None] - seq[:, :, :, 1],
            0.0,
        )
        context = [
            o.available[k],
            o.target[k] - GOAL[1:],
            o.velocity[k],
            o.linear[k] - GOAL[1:],
            o.slope[k],
            o.sigma[k],
            o.track_age[k],
            o.count[k],
            o.quality[k],
        ]
        x = np.column_stack(
            (*context, seq.reshape(len(k), -1), self.quality[k], remaining)
        )
        if x.shape != (len(k), WIDTH) or not np.isfinite(x).all():
            raise ValueError("invalid input to predictive model")
        return x.astype(np.float32)


@dataclass(frozen=True)
class Belief:
    center: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    @property
    def width(self):
        return self.upper - self.lower


class Predictor:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            self.mu = f["mu"]
            self.std = f["std"]
            self.weights = [(f[f"w{i}"], f[f"b{i}"]) for i in range(3)]
            self.factor = f["factor"]
            self.constant = f["constant"]
            self.sigma = f["sigma"]
            self.original = f["original"]
        if self.mu.shape != (WIDTH,) or not np.all(self.std > 0):
            raise ValueError("model dimensions or scales")

    def predict(self, x, base, calibrated=True):
        v = ((x - self.mu) / self.std).clip(-6, 6)
        for i, (w, b) in enumerate(self.weights):
            v = v @ w + b[:, None, :]
            if i < 2:
                v = np.tanh(v)
        median = base + v[:, :, :2].mean(0)
        widths = (np.logaddexp(v[:, :, 2:], 0.0) + 0.012).mean(0)
        if calibrated:
            widths = widths * np.tile(self.factor, 2)
        return Belief(median, median - widths[:, :2], median + widths[:, 2:])


@lru_cache(maxsize=4)
def load_predictor(path):
    return Predictor(path)
