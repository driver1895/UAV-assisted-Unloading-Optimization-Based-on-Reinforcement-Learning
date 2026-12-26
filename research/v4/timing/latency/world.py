"""Delay the use of information without changing any capture, service, observation or label."""

import numpy as np
from ...dynamic.scene import HZ
from ..spec import ROOT, RUN, PANELS, BLOCK, part, sha
from ..kernel import Scene

OUT = ROOT / "latency"
LOCAL = RUN / "latency"
N = 1280
LAGS = (0, 200, 400)
__all__ = ["OUT", "LOCAL", "N", "LAGS", "PANELS", "BLOCK", "part", "sha"]


def design(p):
    if p not in PANELS:
        raise ValueError("unknown group")
    rng = np.random.default_rng(49395)
    return dict(
        keys=941001 + np.arange(N),
        panels=np.full(N, p),
        codes=rng.permutation(N) % 4,
        budget=np.full(N, 6),
        shock=np.full(N, -1),
    )


def delay(post, ms):
    """The predictor stores 200 ms knots. Re-index, do not restart the prediction clock."""
    if ms not in LAGS:
        raise ValueError("only exact 200 ms grid shifts supported")
    if ms == 0:
        return post
    delayed = post.copy()
    live = post[..., 0] >= 0
    delayed[..., 0] += live * (ms * HZ // 1000)
    knots = post[..., 4:].reshape(*post.shape[:-1], 13, 2)
    delayed[..., 4:] = knots[..., np.minimum(12, np.arange(13) + ms // 200), :].reshape(
        *post.shape[:-1], 26
    )
    return delayed


def simulate(a, paths, ms):
    if ms == 0:
        return {k: a[k][:, :, 2] for k in ("status", "ticks", "speed", "passed")}
    model = Scene(
        a["pose"], a["start"], a["prior"], delay(a["post"], ms), a["frame"], paths
    )
    n = len(a["row"])
    # Each capture has the exact same history up to the delivery gate. Missing
    # updates cannot change the trajectory. Re-use those terminal outcomes.
    r, j = np.nonzero(a["post"][:, :, 0] >= 0)
    v = {k: a[k][:, :, 0].copy() for k in ("status", "speed", "ticks", "passed")}
    y = model.simulate(r, j, np.ones(len(r)))
    for name, c in (("status", 0), ("speed", 2), ("ticks", 1), ("passed", 7)):
        v[name][r, j] = y[:, c]
    if len(v["ticks"]) != n:
        raise ValueError("lost rows")
    return v
