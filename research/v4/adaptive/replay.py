"""Chronological replay of one action at a time with policy-dependent missing receipts."""

import numpy as np
from ..timing.experiment import METRICS
from ..timing.latency.study import FIELDS
from .policy import MS, TICKS, History, Receipt, PRIVILEGED, choose, scores


def deliveries(ready, terminal, actual):
    """Simulator-only. Never expose the hidden hold if a packet missed the deadline."""
    release = np.where(ready >= 0, ready + TICKS[actual], -1)
    return Receipt(ready, np.where(release < terminal, release, -1), terminal)


def cache_scores(x, seed):
    return np.concatenate([scores(x[i : i + 512], seed) for i in range(0, len(x), 512)])


def rollout(b, a, lag, arm, cfg, seed=0, cache=None):
    """The same state map is legal because lag and wait only act after the final trigger."""
    n, steps = lag.shape
    if not np.isin(lag, np.arange(3)).all() or len(b["status"]) != lag.size:
        raise ValueError("mismatched sessions")
    idx = np.full(lag.size, -1, int)
    idx[a["row"]] = np.arange(len(a["row"]))
    idx = idx.reshape(n, steps)
    v = {name: b[name].reshape(n, steps).copy() for name in METRICS}
    hist = History(n)
    log = dict(
        p=np.empty((n, steps, 3)),
        slot=np.full(lag.shape, -1, np.int8),
        ready=np.full(lag.shape, -1, int),
        used=np.full(lag.shape, -1, int),
    )
    for t in range(steps):
        eligible = np.flatnonzero(idx[:, t] >= 0)
        r = idx[eligible, t]
        if arm in PRIVILEGED:
            p = np.eye(3)[lag[:, t]]
        else:
            p = hist.predict(arm)
        log["p"][:, t] = p
        if len(r):
            j = choose(
                arm,
                a["x1"][r],
                p[eligible],
                cfg,
                seed,
                None if cache is None else cache[r],
            )
            log["slot"][eligible, t] = j
            # Only after commitment can the simulator resolve the actual successor.
            for state, ms in enumerate(MS):
                active = lag[eligible, t] == state
                pick = (r[active], j[active])
                for k in FIELDS:
                    y = a[k][pick][:, 2] if not ms else a[f"{k}_{ms}"][pick]
                    v[k][eligible[active], t] = y
            v["shots"][eligible, t] = a["prior_shots"][r] + (a["at"][r, j] >= 0)
            v["delivered"][eligible, t] = a["prior_delivered"][r] + (
                a["received"][r, j] >= 0
            )
            v["work"][eligible, t] = a["prior_work"][r] + a["work"][r, j]
            log["ready"][eligible, t] = a["post"][r, j, 0]
        receipt = deliveries(log["ready"][:, t], v["ticks"][:, t], lag[:, t])
        hist.observe(receipt)
        log["used"][:, t] = receipt.consumed
    if np.any(v["shots"] > 6) or np.any(v["delivered"] > v["shots"]):
        raise ArithmeticError("invalid resource accounting")
    return v, log
