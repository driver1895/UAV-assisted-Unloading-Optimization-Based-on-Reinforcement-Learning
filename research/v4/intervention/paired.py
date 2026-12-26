"""Crossed layout/weight bootstrap and exact random-intervention expectations."""

import numpy as np


class Draws:
    def __init__(self, eligible, selected, n=10000):
        if (selected & ~eligible).any() or eligible.ndim != 4:
            raise ValueError("selection outside eligible actions")
        self.s, self.l = eligible.shape[:2]
        self.eligible = eligible
        self.selected = selected
        rng = np.random.default_rng(431)
        self.seeds = rng.multinomial(
            self.s, np.full(self.s, 1 / self.s), size=n
        ).astype(float)
        self.layouts = rng.multinomial(
            self.l, np.full(self.l, 1 / self.l), size=n
        ).astype(float)
        # Re-estimate intervention count within each seed and condition per draw.
        self.rate = selected.sum(1, keepdims=True) / np.maximum(
            1, eligible.sum(1, keepdims=True)
        )
        self.rate_draw = self.by_block(selected) / np.maximum(
            1, self.by_block(eligible)
        )

    def by_block(self, x):
        return (self.layouts @ x.transpose(1, 0, 2, 3).reshape(self.l, -1)).reshape(
            len(self.seeds), self.s, -1
        )

    def means(self, x):
        per = self.layouts @ x.mean((2, 3)).T
        return (self.seeds * per).mean(1) / self.l

    def conditional(self, values, mask):
        x = np.zeros_like(mask, dtype=float)
        x[mask] = values
        return self.means(x) / self.means(mask)

    def random(self, gain):
        return (self.eligible * self.rate * gain).mean()

    def vs_random(self, gain):
        # gain is the metric change for braking everywhere it is possible.
        targeted = self.means(gain * self.selected)
        uniform = self.by_block(gain * self.eligible) * self.rate_draw
        return targeted - (uniform.mean(2) * self.seeds).mean(1) / self.l


def matched_top(score, eligible, selected):
    """Diagnostic only. Preserve exact observed intervention counts in each block."""
    order = np.argsort(-np.where(eligible, score, -np.inf), axis=1, kind="stable")
    rank = np.argsort(order, axis=1)
    keep = rank < selected.sum(1, keepdims=True)
    np.testing.assert_array_equal(keep.sum(1), selected.sum(1))
    assert not (keep & ~eligible).any()
    return keep


def conditional_auc(y, score):
    _, idx = np.unique(score, return_inverse=True)
    positive = np.bincount(idx, weights=y)
    negative = np.bincount(idx, weights=1 - y)
    return (
        positive
        @ (negative.cumsum() - 0.5 * negative)
        / (positive.sum() * negative.sum())
    )


def interval(draw):
    return np.quantile(draw, [0.025, 0.975])
