"""Decision-time inputs only. The proposed action and the decision to use it are distinct."""

from typing import NamedTuple

import numpy as np

from ..lookback.diagnose import cost_score
from ..lookback.policy import predict, load, VIEWS
from ..lookback.records import FIELDS
from ..timing.control import PRE
from ..twostep.physics import A, SPEED, SLOT
from ..twostep.policy import rule
from ..twostep.world import WAIT
from .crossfit import HEAD, K
from . import logit

CANDIDATES = ("cal_summary", "cal_history", "joint")
METHODS = (*VIEWS, *CANDIDATES)


class Proposal(NamedTuple):
    action: np.ndarray
    p: np.ndarray

    @property
    def score(self):
        return self.p[:, 0] - self.p[:, 1]

    def choose(self, g, threshold):
        return np.where(self.score > threshold, self.action, g)


def models():
    return {v: load(K, HEAD, v) for v in VIEWS}


def probabilities(networks, x, h):
    return np.stack([predict(networks[v], x, h, v) for v in VIEWS], axis=1)


def earlier(h):
    gate = h[:, :, FIELDS.index("gate")]
    good = h[:, :, [FIELDS.index("fresh_y"), FIELDS.index("fresh_z")]].any(-1)
    return ((gate == 2) & good).any(1)


def best(p, g):
    a = cost_score(p, g, 1).argmax(1)
    return Proposal(a, p[np.arange(len(g)), a])


def raw(p, g):
    return {v: best(p[:, i], g) for i, v in enumerate(VIEWS)}


def context(p, g, x, h, nominations):
    """Shared event model over the eight non-reference actions per flight."""

    def get(key):
        return x[:, PRE.index(key), None].astype(float)

    wait = WAIT[SLOT][None, :]
    dw = wait - WAIT[SLOT][g, None]
    dv = SPEED[None, :] - SPEED[g, None]
    left = get("front_time") - get("service_estimate") - wait
    old = earlier(h)[:, None].astype(float)
    terms = []
    for i, name in enumerate(VIEWS):
        log_r, log_l = np.moveaxis(logit.odds(p[:, i]), -1, 0)
        nominated = nominations[name].action[:, None] == np.arange(A)
        terms.extend((log_r, log_l, nominated))
    terms.extend(
        (
            dw,
            abs(dw),
            dv,
            abs(dv),
            dw * dv,
            wait,
            wait**2,
            get("service_estimate"),
            left.clip(-0.35, 0.6),
            np.maximum(0.0, -left),
            old,
            old * dw,
            old * dv,
            get("front_time") * dw,
            get("front_time") * dv,
            get("service_estimate") * dw,
            get("service_estimate") * dv,
            (get("scale_y") + get("scale_z")) * dw,
            (get("scale_y") + get("scale_z")) * dv,
        )
    )
    return np.stack(np.broadcast_arrays(*terms), axis=-1)


def propose(fitted, p, g, x, h):
    choices = raw(p, g)
    for view in VIEWS:
        key = "cal_" + view
        original = choices[view]
        q = logit.apply(fitted[key], logit.odds(original.p))
        choices[key] = Proposal(original.action, q)
    z = context(p, g, x, h, choices)
    choices["joint"] = best(logit.apply(fitted["joint"], z), g)
    return choices


def truth(win, g):
    base = win[np.arange(len(g)), g, None]
    return np.stack((~base & win, base & ~win), axis=-1)


def fit(p, g, x, h, win):
    y = truth(win, g)
    nominations = raw(p, g)
    result = {}
    for name, choice in nominations.items():
        selected = y[np.arange(len(g)), choice.action]
        result["cal_" + name] = logit.fit(logit.odds(choice.p), selected)
    z = context(p, g, x, h, nominations)
    other = np.arange(A) != g[:, None]
    result["joint"] = logit.fit(z[other], y[other], per_layout=A - 1)
    return result


class Controller:
    """No top-k operation or dependence on other flights at runtime."""

    def __init__(self, cfg, networks, fitted, method, threshold):
        if method not in CANDIDATES or not np.isfinite(threshold):
            raise ValueError("unknown calibrated policy")
        self.cfg, self.networks, self.fitted = cfg, networks, fitted
        self.method, self.threshold = method, threshold
        self.previous = None

    def choose(self, x, stage):
        g = rule(x, stage, self.cfg)
        if stage:
            return g
        if self.method == "joint":
            p = probabilities(self.networks, x, self.previous)
            candidate = propose(self.fitted, p, g, x, self.previous)["joint"]
        else:
            view = self.method.removeprefix("cal_")
            p = predict(self.networks[view], x, self.previous, view)
            selected = best(p, g)
            q = logit.apply(self.fitted[self.method], logit.odds(selected.p))
            candidate = Proposal(selected.action, q)
        return candidate.choose(g, self.threshold)
