"""Paired layout/seed bootstrap of an exact finite mixture, including fractional tails."""

import numpy as np
from ...conditional.spec import ALPHA, WEIGHT

COLUMNS = ("success", "severity", "shots", "busy_s", "head_mass", "head_cost")
METRICS = (*COLUMNS[:4], "cvar", "risk")


class Distribution:
    """Compress only the common high-cost prefix. Check the cutoff afresh for each draw."""

    def __init__(self, v, mass):
        c = v["severity"]
        self.k, self.n, branches = c.shape
        if (
            branches != 3
            or mass.shape != (self.n, 3)
            or np.any(mass < 0)
            or not np.all(mass.sum(1) == 15)
            or not np.isfinite(c).all()
        ):
            raise ValueError("invalid mixture")
        self.tail = ALPHA * 15 * self.n * self.k
        order = np.argsort(-c, axis=None)
        self.s, self.i, j = np.unravel_index(order, c.shape)
        self.y = c.ravel()[order]
        self.w = mass[self.i, j]
        accum = self.w.cumsum()
        # Most draws put the quantile inside this band. Outliers are always recomputed.
        self.left = int(np.searchsorted(accum, self.tail * 0.91))
        self.right = min(len(order), int(np.searchsorted(accum, self.tail * 1.10)) + 1)
        x = [(v[key] * mass[None, :, :]).sum(2) / 15 for key in COLUMNS[:4]]
        for vals in (self.w, self.y * self.w):
            x.append(
                np.bincount(
                    order[: self.left] // 3,
                    weights=vals[: self.left],
                    minlength=self.n * self.k,
                ).reshape(self.k, self.n)
            )
        self.matrix = np.stack(x, axis=2).transpose(1, 0, 2).reshape(self.n, -1)

    def exact(self, group, seed):
        w = self.w * group[self.i] * seed[self.s]
        return (
            np.minimum(w, np.maximum(0, self.tail - (w.cumsum() - w)))
            @ self.y
            / self.tail
        )

    def result(self, z, group, seed):
        if self.k == 1:
            seed = np.ones((len(group), 1), int)
        z = np.einsum(
            "ij,ijk->ik", seed, z.reshape(len(group), self.k, -1), optimize=False
        )
        part = slice(self.left, self.right)
        w = group[:, self.i[part]] * seed[:, self.s[part]] * self.w[part]
        remaining = self.tail - z[:, 4]
        total = w.cumsum(axis=1)
        draw = np.minimum(w, np.maximum(0, remaining[:, None] - (total - w)))
        tail = (z[:, 5] + draw @ self.y[part]) / self.tail
        for row in np.flatnonzero((remaining < 0) | (total[:, -1] < remaining)):
            tail[row] = self.exact(group[row], seed[row])
        point = z[:, :4] / (self.n * self.k)
        return np.column_stack(
            [point, tail, (1 - WEIGHT) * point[:, 1] + WEIGHT * tail]
        )


def evaluate(dist, seeds=5, draws=10000, block=128):
    """First row is the observed sample. Common draws for all scenarios and policies."""
    rng = np.random.default_rng(49514)
    s = rng.multinomial(seeds, np.full(seeds, 1 / seeds), size=draws)
    s = np.vstack([np.ones(seeds, int), s])
    n = next(iter(dist.values())).n
    design = np.concatenate([d.matrix for d in dist.values()], axis=1)
    out = {key: [] for key in dist}
    for start in range(0, draws + 1, block):
        end = min(draws + 1, start + block)
        g = rng.multinomial(n, np.full(n, 1 / n), size=end - start)
        if not start:
            g[0] = 1
        z = g.astype(float) @ design
        index = 0
        for key, d in dist.items():
            size = d.matrix.shape[1]
            out[key].append(d.result(z[:, index : index + size], g, s[start:end]))
            index += size
    return {key: np.concatenate(cols) for key, cols in out.items()}
