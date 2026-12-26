"""Mission metrics and paired two-way bootstrap including the exact weighted upper tail."""

import numpy as np
from ..braking.safety import describe, endpoints, tail_mean
from .spec import ALPHA, WEIGHT, TOL, LIMIT
from .cost import severity, risk

KEYS = (
    "success",
    "collision",
    "g1",
    "g2",
    "boundary",
    "timeout",
    "shots",
    "busy_s",
    "penalized_s",
    "collision_v2",
    "boundary_v2",
    "severity",
    "cvar",
    "risk",
)


def summary(a):
    cost = severity(a["status"], a["speed"])
    return dict(
        **describe(a),
        severity=cost.mean(),
        cvar=tail_mean(cost, ALPHA),
        risk=risk(cost),
    )


def average(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in KEYS}


def weighted_tail(values, weights, count):
    """Worst count units, splitting the boundary mass; values must be sorted descending."""
    if (np.diff(values) > 0).any() or not 0 < count:
        raise ValueError("expected sorted descending costs and positive mass")
    acc = np.cumsum(weights, axis=1, dtype=np.float64)
    if (acc[:, -1] < count - 1.0e-8).any():
        raise ValueError("insufficient weight")
    np.minimum(acc, count, out=acc)
    # Sum over the jumps in the cost levels (integration by parts).
    return (acc @ -np.diff(values, append=0.0)) / count


class Paired:
    def __init__(self, shape, repeats=10000):
        self.shape = shape
        s, n, c = shape
        rng = np.random.default_rng(49032)
        self.seeds = rng.multinomial(s, np.full(s, 1.0 / s), size=repeats)
        self.layouts = rng.multinomial(n, np.full(n, 1.0 / n), size=repeats)
        self.ld = self.layouts.astype(float)
        self.total = s * n * c

    def mean(self, x):
        if x.shape != self.shape:
            raise ValueError("expected [policy,layout,condition]")
        return ((self.ld @ x.sum(2, dtype=float).T) * self.seeds).sum(1) / self.total

    def tail(self, cost):
        if cost.shape != self.shape:
            raise ValueError("unpaired tail input")
        order = np.argsort(-cost.ravel())
        sid, layout, _ = np.unravel_index(order, cost.shape)
        values = cost.ravel()[order]
        count = ALPHA * len(order)
        out = np.empty(len(self.seeds))
        # Usually only the most severe third is needed. If that prefix has
        # insufficient weight in any draw, calculate the full row instead.
        first = min(len(order), int(np.ceil(len(order) * 0.36)))
        for j in range(0, len(out), 256):
            k = slice(j, j + 256)

            def weights(n):
                return self.seeds[k, sid[:n]] * self.layouts[k, layout[:n]]

            w = weights(first)
            if (w.sum(1) < count).any():
                w = weights(len(order))
            out[k] = weighted_tail(values[: w.shape[1]], w, count)
        return out

    def values(self, a):
        data = endpoints(a)
        cost = severity(a["status"], a["speed"])
        out = {k: self.mean(data[k]) for k in KEYS if k in data}
        out["severity"] = self.mean(cost)
        out["cvar"] = self.tail(cost)
        out["risk"] = (1 - WEIGHT) * out["severity"] + WEIGHT * out["cvar"]
        return out


def paired_rows(panel, tables, draws, pairs):
    rows = []
    for candidate, ref in pairs:
        for key in KEYS:
            diff = draws[candidate][key] - draws[ref][key]
            lo, hi = np.quantile(diff, [0.025, 0.975])
            rows.append(
                dict(
                    panel=panel,
                    arm=candidate,
                    ref=ref,
                    metric=key,
                    delta=tables[candidate][key] - tables[ref][key],
                    low=lo,
                    high=hi,
                    draws=len(diff),
                )
            )
    return rows


def verdict(rows, candidate, ref):
    d = {
        r["metric"]: r
        for r in rows
        if r["arm"] == candidate and r["ref"] == ref and r["panel"] == "mean"
    }
    passed = dict(
        success=bool(d["success"]["low"] > -TOL),
        risk=bool(d["risk"]["high"] < 0),
        timeout=bool(d["timeout"]["high"] <= LIMIT),
    )
    return dict(arm=candidate, ref=ref, **passed, passed=all(passed.values()))


def report(panels, read, pairs, root, prefix):
    from ..window.score import write

    tables = []
    contrasts = []
    means = {}
    aggregate = {}
    by_seed = []
    b = None
    for panel in panels:
        data = read(panel)
        if b is None:
            b = Paired(next(iter(data.values()))["status"].shape)
        values = {k: summary(a) for k, a in data.items()}
        draws = {k: b.values(a) for k, a in data.items()}
        for k, a in data.items():
            tables.append(dict(panel=panel, arm=k, **values[k]))
            means.setdefault(k, []).append(values[k])
            for i in range(b.shape[0]):
                by_seed.append(
                    dict(
                        panel=panel,
                        arm=k,
                        seed=i,
                        **summary({z: v[i] for z, v in a.items()}),
                    )
                )
            if k not in aggregate:
                aggregate[k] = {j: np.zeros_like(v) for j, v in draws[k].items()}
            for j, v in draws[k].items():
                aggregate[k][j] += v / len(panels)
        contrasts.extend(paired_rows(panel, values, draws, pairs))
        print("scored", panel, flush=True)
    overall = {k: average(v) for k, v in means.items()}
    tables.extend(dict(panel="mean", arm=k, **v) for k, v in overall.items())
    contrasts.extend(paired_rows("mean", overall, aggregate, pairs))
    write(prefix + "_summary.csv", tables, root)
    write(prefix + "_pairs.csv", contrasts, root)
    write(prefix + "_seeds.csv", by_seed, root)
    write(prefix + "_checks.csv", [verdict(contrasts, *p) for p in pairs], root)
    return overall
