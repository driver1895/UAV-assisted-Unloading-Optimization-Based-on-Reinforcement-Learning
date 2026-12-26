"""Whole-layout paired bootstrap. Every training seed has a separately recomputed tail."""

import numpy as np
from ..conditional.cost import severity
from ..conditional.spec import ALPHA, WEIGHT
from ..dynamic.scene import HZ
from .world import SEEDS

NAMES = (
    "success",
    "severity",
    "shots",
    "busy_s",
    "duration_s",
    "collision",
    "boundary",
    "timeout",
    "collision_v2",
    "first_gate",
    "second_gate",
    "cvar",
    "risk",
)
DRAWS = 10000


def features(v):
    st = v["status"]
    hit = st == 2
    return np.column_stack(
        (
            st == 1,
            severity(st, v["speed"]),
            v["shots"],
            v["work"] / HZ,
            v["ticks"] / HZ,
            hit,
            st == 3,
            st == 4,
            hit * v["speed"] ** 2,
            hit & (v["passed"] == 0),
            hit & (v["passed"] == 1),
        )
    )


class Tail:
    """Sum a fixed upper prefix, selecting the exact fractional boundary in a small band."""

    def __init__(self, cost):
        self.k = ALPHA * len(cost)
        self.order = np.argsort(-cost)
        self.c = cost[self.order]
        pad = max(2, int(np.sqrt(self.k) * 4))
        self.lo = max(0, int(self.k) - pad)
        self.hi = min(len(cost), int(self.k) + pad + 1)
        self.pre = (np.argsort(self.order) < self.lo).astype(float)
        self.sum = self.pre * cost

    def evaluate(self, w, counts, costs):
        lo, hi = self.lo, self.hi
        count = self.k - counts
        z = w[:, self.order[lo:hi]]
        total = z.cumsum(1)
        d = np.minimum(z, np.maximum(0, count[:, None] - (total - z)))
        r = costs + d @ self.c[lo:hi]
        for i in np.flatnonzero((count < 0) | (count > total[:, -1])):
            full = w[i, self.order]
            r[i] = (
                np.minimum(full, np.maximum(0, self.k - full.cumsum() + full)) @ self.c
            )
        return r / self.k


def aggregate(groups, draws=DRAWS, width=128):
    n = len(next(iter(groups.values()))[0]["status"])
    models = []
    spans = {}
    for arm, values in groups.items():
        if len(values) not in (1, len(SEEDS)):
            raise ValueError("expected deterministic policy or all seeds")
        start = len(models)
        for v in values:
            m = features(v)
            if m.shape != (n, len(NAMES) - 2):
                raise ValueError("unpaired outcomes")
            models.append((m, Tail(m[:, 1])))
        spans[arm] = slice(start, len(models))
    matrix = np.column_stack([np.column_stack((m, t.pre, t.sum)) for m, t in models])
    rng = np.random.default_rng(49630)
    k = len(SEEDS)
    multiplicity = np.vstack(
        [np.ones(k, int), rng.multinomial(k, np.full(k, 1 / k), draws)]
    )
    summary = {arm: [] for arm in groups}
    fixed = []
    for i in range(0, draws + 1, width):
        size = min(width, draws + 1 - i)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=size)
        if i == 0:
            weights[0] = 1
        base = (weights.astype(float) @ matrix).reshape(size, len(models), len(NAMES))
        for col, (_, t) in enumerate(models):
            z = base[:, col, :]
            z[:, -2] = t.evaluate(weights, z[:, -2], z[:, -1])
            z[:, :-2] /= n
            z[:, -1] = (1 - WEIGHT) * z[:, 1] + WEIGHT * z[:, -2]
        for arm, sl in spans.items():
            z = base[:, sl, :]
            if not i:
                for seed, row in enumerate(z[0]):
                    fixed.append(
                        dict(arm=arm, seed=seed, **dict(zip(NAMES, row, strict=True)))
                    )
            if z.shape[1] > 1:
                value = (
                    np.einsum(
                        "ijk,ij->ik", z, multiplicity[i : i + size], optimize=False
                    )
                    / k
                )
            else:
                value = z[:, 0].copy()
            summary[arm].append(value)
    return {arm: np.concatenate(v) for arm, v in summary.items()}, fixed


def interval(delta):
    low, high = np.quantile(delta[1:], [0.025, 0.975], axis=0)
    row = {}
    for j, k in enumerate(NAMES):
        row[k], row[k + "_lo"], row[k + "_hi"] = delta[0, j], low[j], high[j]
    row["gate"] = bool(
        row["success_lo"] > 0
        and row["risk_hi"] < 0
        and row["shots_lo"] >= -0.1
        and row["shots_hi"] <= 0.1
        and row["busy_s_lo"] >= -0.02
        and row["busy_s_hi"] <= 0.02
    )
    return row
