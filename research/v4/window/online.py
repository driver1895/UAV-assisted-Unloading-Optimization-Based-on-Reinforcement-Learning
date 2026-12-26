"""Recent-flight reliability adaptation. Needs completed gate outcomes, no scene labels."""

from collections import deque
import numpy as np
from ..approach.encoding import sigmoid, logit
from .runtime import Law

BATCH = 32
MEMORY = 512
PRIOR = np.array([0.0, 0.0, 0.0, 1.0])
PENALTY = np.array([2.0, 18.0, 6.0, 6.0])


def inputs(p, q, g):
    """Common intercept, a shrunk gate contrast and two monotone logit features."""
    return np.column_stack(
        [
            np.ones(len(p)),
            np.asarray(g) - 0.5,
            logit(p).clip(-6, 6),
            logit(q).clip(-6, 6),
        ]
    )


def coefficients(x, y, dual):
    """Ridge logistic fit, trying the four possible active sets of the two slopes."""
    if not len(y):
        return PRIOR.copy()
    best = None
    loss = np.inf
    for cols in ([(0, 1, 2, 3), (0, 1, 2)] if dual else []) + [(0, 1, 3), (0, 1)]:
        idx = list(cols)
        z = x[:, idx]
        base = PRIOR[idx]
        ridge = PENALTY[idx]
        a = base.copy()

        def objective(v):
            pred = z @ v
            return (
                np.logaddexp(0, pred).sum() - y @ pred + 0.5 * (ridge @ (v - base) ** 2)
            )

        for _ in range(16):
            pred = sigmoid(z @ a)
            grad = z.T @ (pred - y) + ridge * (a - base)
            if abs(grad).max() < 1.0e-7:
                break
            h = z.T @ (z * (pred * (1 - pred))[:, None]) + np.diag(ridge)
            change = np.linalg.solve(h, grad)
            before = objective(a)
            while (
                objective(a - change) > before + 1.0e-10 and abs(change).max() > 1.0e-10
            ):
                change *= 0.5
            a -= change
        if (a[2:] < 0).any():
            continue
        full = np.zeros(4)
        full[idx] = a
        value = objective(a) + 0.5 * sum(
            PENALTY[k] * PRIOR[k] ** 2 for k in (2, 3) if k not in idx
        )
        if value < loss:
            loss = value
            best = full
        # An interior solution satisfies all the constraints.
        if len(idx) == (4 if dual else 3) and (dual or idx == [0, 1, 3]):
            break
    if best is None or not np.isfinite(best).all():
        raise ValueError("invalid history calibration")
    return best


def combine(w, m, gate, coeff):
    """Preserve a normalized law while recalibrating the total hit probability."""
    if np.array_equal(coeff, PRIOR):
        return m
    p, q = w.risk, m.risk
    features = inputs(p, q, gate)
    risk = sigmoid(features @ coeff)
    weight = coeff[2] / max(coeff[2] + coeff[3], 1.0e-12)
    share = (
        weight * w.mass[:, :5] / p[:, None] + (1 - weight) * m.mass[:, :5] / q[:, None]
    )
    return Law(m.times, np.column_stack([share * risk[:, None], 1.0 - risk]))


class RollingRisk:
    """No true timestamps, gate center, depth, family, layout or flight state in the fit.

    Begin with M. Keep the parameters fixed during each group of 32 missions.
    After this group has completed, supply a matched block of archived forecasts
    and binary gate outcomes to finish(). Unknown outcomes must be coded as -1.
    """

    def __init__(self, dual=True, *, memory=MEMORY):
        if memory not in (64, MEMORY):
            raise ValueError("validated memory lengths are 64 and 512")
        self.dual = dual
        self.coeff = PRIOR.copy()
        self.blocks = deque(maxlen=memory // BATCH)
        self.counts = np.zeros(2, int)
        self.hits = np.zeros(2, int)

    def predict(self, w, m, slot):
        k = np.broadcast_to(np.asarray(slot), m.risk.shape)
        if (
            not np.isin(k, (0, 1)).all()
            or w.mass.shape != m.mass.shape
            or not np.array_equal(w.times, m.times)
        ):
            raise ValueError("paired decisions required")
        return combine(w, m, k, self.coeff)

    def finish(self, p, q, outcomes):
        if (
            p.shape != q.shape
            or p.shape != outcomes.shape
            or p.shape != (BATCH, 2)
            or not np.isin(outcomes, (-1, 0, 1)).all()
        ):
            raise ValueError("expected one completed block of gate outcomes")
        known = outcomes >= 0
        for values in (p[known], q[known]):
            if not (np.isfinite(values) & (values >= 0) & (values <= 1)).all():
                raise ValueError("missing or invalid forecast for completed event")
        gate = np.nonzero(known)[1]
        x = inputs(p[known], q[known], gate)
        self.blocks.append((x, outcomes[known].astype(float), gate))
        z, y, g = map(np.concatenate, zip(*self.blocks))
        self.coeff = coefficients(z, y, self.dual)
        self.counts = np.bincount(g, minlength=2)
        self.hits = np.bincount(g[y == 1], minlength=2)

    def rates(self, initial):
        return np.where(
            self.counts > 0, (self.hits + 0.5) / (self.counts + 1.0), initial
        )


INITIAL = np.array([0.15, 0.45, 0.2, 0.2])


class AdaptiveRisk:
    """Mix fixed predictors and short/long feedback memories using resolved outcomes only."""

    def __init__(self):
        self.fast = RollingRisk(memory=64)
        self.slow = RollingRisk()
        self.weights = INITIAL.copy()

    def components(self, w, m, slot):
        return (w, m, self.fast.predict(w, m, slot), self.slow.predict(w, m, slot))

    def predict(self, w, m, slot):
        laws = self.components(w, m, slot)
        return Law(
            m.times, sum(v.mass * weight for v, weight in zip(laws, self.weights))
        )

    def finish(self, p, q, outcomes):
        # Reconstruct exactly the issued binary probabilities BEFORE updating either
        # calibrator. Only the forecasting pair and previous weights are required.
        if p.shape != (BATCH, 2) or p.shape != q.shape or p.shape != outcomes.shape:
            raise ValueError("expected one completed block")
        mask = outcomes >= 0
        i, j = np.nonzero(mask)
        a, b = p[i, j], q[i, j]
        x = inputs(a, b, j)
        estimates = [a, b]
        for predictor in (self.fast, self.slow):
            c = predictor.coeff
            estimates.append(b if np.array_equal(c, PRIOR) else sigmoid(x @ c))
        probabilities = np.stack(estimates)
        realized = np.where(outcomes[i, j] == 1, probabilities, 1 - probabilities)
        scores = np.log(self.weights) + 0.5 * np.log(realized.clip(1.0e-12, 1.0)).sum(1)
        raw = np.exp(scores - scores.max())
        self.fast.finish(p, q, outcomes)
        self.slow.finish(p, q, outcomes)
        self.weights = (
            0.9 * raw / raw.sum() + 0.1 * INITIAL if mask.any() else self.weights
        )
