"""Optional observable-only mixture of smooth motion and constant-speed reflections.

The prior includes an abrupt reversal family. None of the actual gate parameters,
layout metadata, future poses or motion labels enter the estimator.
"""

from functools import lru_cache

import numpy as np

from .env import Fleet
from .scene import GOAL
from .vision import Tracks

# Upper/lower bounds and periods are unknown. Integrate an uncertain constant
# center analytically for each of these hypotheses. Uniform priors on each grid.
AMPLITUDE = np.array([[0.35, 0.50, 0.65, 0.80, 0.95], [0.55, 0.70, 0.85, 1.0, 1.15]])
RATE = np.linspace(0.45, 1.55, 8)
PHASE = np.arange(48) * (4.0 / 48)
N = len(PHASE) * len(RATE) * AMPLITUDE.shape[1]
LIMIT = 128
BIAS_VAR = 0.14**2


@lru_cache(maxsize=1)
def templates():
    """Positions at the 20 Hz camera clock. The period is four normalized lengths."""
    t = np.arange(421) * 0.05
    phase = (t[:, None, None] * RATE[None, :, None] + PHASE[None, None, :]) % 4
    unit = 1.0 - np.abs(phase - 2.0)
    position = AMPLITUDE[None, :, :, None, None] * unit[:, None, None, :, :]
    table = position.reshape(len(t), 2, N).astype(np.float32)
    table.flags.writeable = False
    return table


def logsum(x):
    peak = x.max(-1)
    return peak + np.log(np.exp(x - peak[..., None]).sum(-1))


class ReflectionTracks(Tracks):
    def __init__(self, n, prior):
        super().__init__(n)
        if not 0 < prior < 1:
            raise ValueError("reflection prior must be strictly between zero and one")
        self.prior = float(prior)
        self.offset = np.zeros((n, 2, N), np.float32)
        self.var = np.full((n, 2), BIAS_VAR, np.float32)
        self.score = np.full((n, 2, N), -np.log(N), np.float32)
        self.posterior = np.full(n, prior, dtype=np.float64)
        self.idx = np.zeros((n, 2, LIMIT), np.int32)
        self.w = np.zeros((n, 2, LIMIT), np.float32)
        self.small_offset = np.zeros_like(self.w)

    def update_bank(self, k, t, current, edges):
        # Tracks.deliver has already cleared counts when the observed plane changes.
        reset = k[~self.count[k].any(1)]
        self.score[reset] = -np.log(N)
        self.var[reset] = BIAS_VAR
        self.offset[reset] = 0
        super().update_bank(k, t, current, edges)
        expected = templates()[np.rint(t * 20).astype(int)]
        obs = (edges > 0).astype(np.float32)
        var = self.var[k] + np.where(edges == 2, 0.042, 0.092).astype(np.float32) ** 2
        error = (
            (current - GOAL[1:]).astype(np.float32)[..., None]
            - expected
            - self.offset[k]
        )
        self.score[k] -= (
            0.5 * obs[..., None] * (np.log(var)[..., None] + error**2 / var[..., None])
        )
        gain = self.var[k] * obs / var
        self.offset[k] += gain[..., None] * error
        self.var[k] *= 1.0 - gain

        # Bayes factor of the two axes under a shared type of opening mechanism.
        evidence = (logsum(self.score[k]) - logsum(self.logp[k])).sum(1)
        odds = np.log(self.prior / (1 - self.prior)) + evidence
        self.posterior[k] = 1 / (1 + np.exp(-np.clip(odds, -40.0, 40.0)))
        # Limit only extrapolation work. Evidence updates always use the entire bank.
        idx = np.argpartition(-self.score[k], LIMIT - 1, axis=-1)[..., :LIMIT]
        best = np.take_along_axis(self.score[k], idx, axis=-1)
        self.idx[k] = idx
        self.w[k] = np.exp(best - logsum(best)[..., None])
        self.small_offset[k] = np.take_along_axis(self.offset[k], idx, axis=-1)

    def forecast(self, seconds, available):
        mean, rate, sd = super().forecast(seconds, available)
        # A single position observation cannot establish motion direction.
        use = available & (self.count >= 2)
        lanes, axis = np.nonzero(use)
        if not len(lanes):
            return mean, rate, sd
        base = seconds[lanes] * 20
        left = np.floor(base).astype(int)
        if (left < 0).any() or (left >= len(templates()) - 1).any():
            raise ValueError("flight horizon exceeds reflection table")
        indices = self.idx[lanes, axis]
        low = templates()[left[:, None], axis[:, None], indices]
        high = templates()[left[:, None] + 1, axis[:, None], indices]
        prediction = (
            low + (high - low) * (base - left)[:, None] + self.small_offset[lanes, axis]
        )
        weight = self.w[lanes, axis]
        mu = (weight * prediction).sum(1)
        v = (weight * (high - low)).sum(1) * 20
        var = self.var[lanes, axis] + (weight * (prediction - mu[:, None]) ** 2).sum(1)
        alpha = self.posterior[lanes]
        delta = mu + GOAL[1:][axis] - mean[use]
        spread = (
            (1.0 - alpha) * sd[use] ** 2
            + alpha * var
            + alpha * (1.0 - alpha) * delta**2
        )
        sd[use] = np.sqrt(np.maximum(spread, 0))
        rate[use] = np.clip((1.0 - alpha) * rate[use] + alpha * v, -1.5, 1.5)
        mean[use] += alpha * delta
        mean[:] = GOAL[1:] + np.clip(mean - GOAL[1:], -1.28, 1.28)
        return mean, rate, sd


class ReflectionFleet(Fleet):
    """Drop-in inference option. All exposure, motion and resource rules stay unchanged."""

    def __init__(self, cases, engine="auto", spatial=False, prior=0.2):
        super().__init__(cases, engine, spatial)
        self.track = ReflectionTracks(self.n, prior)

    def _fresh_batch(self, cases):
        return ReflectionFleet(
            cases, self.engine, self.voxels is not None, self.track.prior
        )
