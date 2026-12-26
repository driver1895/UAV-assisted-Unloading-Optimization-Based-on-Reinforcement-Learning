"""Causal group calibration. No method observes a switch time, a family or a hidden gate."""

from collections import deque
from functools import lru_cache
import numpy as np
from ..approach.encoding import logit, sigmoid
from ..window.online import coefficients, inputs, PRIOR

BATCH = 16
METHODS = ("rate", "ridge64", "ridge512", "filter")


@lru_cache(maxsize=1)
def grid():
    # Offset at logit=-1, departure from unit slope and a gate contrast.
    v = (
        np.array(
            np.meshgrid(
                np.linspace(-1.6, 1.6, 17), np.arange(-2, 3) * 0.25, [-0.4, 0.0, 0.4]
            )
        )
        .reshape(3, -1)
        .T
    )
    w = np.exp(-0.5 * ((v / np.array([0.46, 0.24, 0.20])) ** 2).sum(1))
    v.flags.writeable = False
    w = w / w.sum()
    w.flags.writeable = False
    return v, w


def features(p, g):
    h = logit(p)
    return np.column_stack((np.ones(len(p)), 1 + h, g - 0.5))


class Filter:
    """A discrete prior on calibration changes and a fixed hazard between batches."""

    def __init__(self, hazard=0.06):
        if not 0 <= hazard <= 1:
            raise ValueError("hazard outside [0,1]")
        self.v, self.prior = grid()
        self.weight = self.prior.copy()
        self.hazard = hazard

    def predict(self, p, g):
        return sigmoid(logit(p) + features(p, g) @ (self.weight @ self.v))

    def finish(self, p, g, y):
        if not len(y):
            return
        z = features(p, g) @ self.v.T + logit(p)[:, None]
        evidence = (y[:, None] * z - np.logaddexp(0, z)).sum(0)
        score = np.log(self.weight.clip(1e-200)) + 0.85 * evidence
        w = np.exp(score - score.max())
        self.weight = (1 - self.hazard) * w / w.sum() + self.hazard * self.prior


class Stream:
    """One state per independently deployed policy. Only finish() can change estimates."""

    def __init__(self, base):
        self.base = np.asarray(base, dtype=float)
        if self.base.shape != (2,) or not ((self.base > 0) & (self.base < 1)).all():
            raise ValueError("source rates required")
        self.history = deque(maxlen=512 // BATCH)
        self.params = {n: PRIOR.copy() for n in (64, 512)}
        self.rate = self.base.copy()
        self.filter = Filter()

    def predict(self, p):
        if (
            p.shape != (BATCH, 2)
            or not np.isfinite(p).all()
            or ((p < 0) | (p > 1)).any()
        ):
            raise ValueError("missing or invalid static probabilities")
        q = p.ravel()
        g = np.tile([0, 1], BATCH)
        x = inputs(q, q, g)
        return dict(
            rate=np.broadcast_to(self.rate, p.shape).copy(),
            ridge64=sigmoid(x @ self.params[64]).reshape(p.shape),
            ridge512=sigmoid(x @ self.params[512]).reshape(p.shape),
            filter=self.filter.predict(q, g).reshape(p.shape),
        )

    def finish(self, p, feedback):
        if feedback.shape != (BATCH, 2) or not np.isin(feedback, (-1, 0, 1)).all():
            raise ValueError("invalid completed block")
        if (
            p.shape != feedback.shape
            or not np.isfinite(p).all()
            or ((p < 0) | (p > 1)).any()
        ):
            raise ValueError("invalid static probabilities")
        take = feedback >= 0
        self.filter.finish(p[take], np.nonzero(take)[1], feedback[take])
        self.history.append((p.copy(), feedback.copy()))
        for n in (64, 512):
            pp, yy = map(np.concatenate, zip(*list(self.history)[-n // BATCH :]))
            k = yy >= 0
            z = pp[k]
            self.params[n] = coefficients(inputs(z, z, np.nonzero(k)[1]), yy[k], False)
            if n == 64:
                self.rate = ((yy == 1).sum(0) + 8 * self.base) / (k.sum(0) + 8)


def forward(static, feedback, rates):
    if len(static) != len(feedback) or len(static) % BATCH:
        raise ValueError("incomplete flight batch")
    state = Stream(rates)
    result = {method: np.empty_like(static, dtype=float) for method in METHODS}
    for j in range(0, len(static), BATCH):
        sl = slice(j, j + BATCH)
        before = state.predict(static[sl])
        for name, p in before.items():
            result[name][sl] = p
        state.finish(static[sl], feedback[sl])
    return result
