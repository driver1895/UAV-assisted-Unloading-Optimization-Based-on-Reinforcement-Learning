"""Small causal predictor for an observed aperture. Inference uses NumPy alone."""

from dataclasses import replace
import numpy as np
from .scene import GOAL

WIDTH = 25


class History:
    """Latest four delivered height measurements of the current tracked plane."""

    def __init__(self, n):
        self.z = np.zeros((n, 4, 3))
        self.plane = np.full(n, -20.0)
        self.last = np.full(n, -1.0)

    def observe(self, obs):
        height = obs.available[:, 1] & obs.active
        plane = obs.xyz[:, 0] + obs.dist
        stamp = obs.time - obs.track_age[:, 1]
        # The public tracker increments count only for a valid edge. A fresh
        # lateral-only observation never creates a duplicate height measurement.
        changed = obs.known & (np.abs(plane - self.plane) > 0.4)
        self.z[changed] = 0.0
        self.last[changed] = -1.0
        self.plane[obs.known] = plane[obs.known]
        add = height & (stamp > self.last + 1e-6)
        if add.any():
            self.z[add, 1:] = self.z[add, :-1]
            self.z[add, 0, 0] = obs.center[add, 1] - GOAL[2]
            self.z[add, 0, 1] = stamp[add]
            self.z[add, 0, 2] = obs.quality[add, 1] / 2
            self.last[add] = stamp[add]
        return np.flatnonzero(height & (obs.eta <= 2.5))

    def features(self, o, idx):
        # Encode irregular times relative to the desired forecast instant.
        hist = self.z[idx].copy()
        hist[:, :, 1] = np.where(
            hist[:, :, 2] > 0, (o.time[idx] + o.eta[idx])[:, None] - hist[:, :, 1], 0.0
        )
        context = np.column_stack(
            (
                o.target[idx, 1] - GOAL[2],
                o.slope[idx, 1],
                o.sigma[idx, 1],
                o.velocity[idx, 1],
                o.linear[idx, 1] - GOAL[2],
                o.eta[idx],
                o.center[idx, 0] - GOAL[1],
                o.target[idx, 0] - GOAL[1],
                o.slope[idx, 0],
                o.sigma[idx, 0],
                o.velocity[idx, 0],
                o.track_age[idx, 0],
                o.quality[idx, 0] / 2,
            )
        )
        return np.column_stack((context, hist.reshape(len(idx), 12))).astype(np.float32)


def revise(obs, ids, values):
    target = obs.target.copy()
    target[ids, 1] = GOAL[2] + np.clip(values - GOAL[2], -1.28, 1.28)
    return replace(obs, target=target)


class Correction:
    def __init__(self, file):
        with np.load(file, allow_pickle=False) as data:
            self.mu = data["mu"]
            self.sd = data["sd"]
            self.gain = float(data["gain"])
            self.layers = [(data[f"w{i}"], data[f"b{i}"]) for i in range(3)]
        if self.mu.shape != (WIDTH,) or not np.all(self.sd > 0):
            raise ValueError("unexpected height model")

    def predict(self, x):
        v = ((x - self.mu) / self.sd).clip(-6, 6)
        for i, (w, b) in enumerate(self.layers):
            v = v @ w + b
            if i < 2:
                v = np.tanh(v)
        return v[:, 0].clip(-1.2, 1.2)

    def apply(self, o, history, gain=None):
        ids = history.observe(o)
        if not len(ids):
            return o
        factor = self.gain if gain is None else gain
        z = o.target[ids, 1] + factor * self.predict(history.features(o, ids))
        return revise(o, ids, z)
