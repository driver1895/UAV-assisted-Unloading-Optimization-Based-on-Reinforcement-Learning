"""Deployment risk inputs end at commitment. No terminal state, future or family label."""

from functools import lru_cache
import numpy as np
import torch
from torch import nn
from ..approach.encoding import sigmoid, logit
from ..conditional.factor import Forecaster
from ..window.forecast import HALF, LAG, travel
from .spec import ROOT

FILE = ROOT / "reliability.pt"


def design(x, q, g):
    if (
        x.ndim != 2
        or x.shape[1] != 66
        or (x[:, 58:60] != 0).any()
        or q.shape != (len(x), 3, 2, 3)
    ):
        raise ValueError("one pre-intervention packet per decision")
    if (
        not np.isfinite(x).all()
        or not np.isfinite(q).all()
        or not np.isin(g, [0, 1]).all()
    ):
        raise ValueError("invalid forecast")
    t = travel(x, np.array([0.0, 0.5, 1.0]))[:, :, None]
    u = x[:, None, 56:58]
    projected = (
        x[:, None, 47:49]
        + u * t
        + (x[:, None, 50:52] - u) * LAG * (-np.expm1(-t / LAG))
    )
    mean, sd, aim = q[..., 0], q[..., 1].clip(0.04, 2), q[..., 2]
    # The three archived queries straddle nominal ETA. Approximate the distribution
    # of lateral and vertical clearance independently, then learn its residual error.
    error = abs(mean - projected)
    margin = (HALF - error) / sd
    clear = sigmoid(1.7 * margin) - sigmoid(-1.7 * (HALF + error) / sd)
    geom = 1 - clear.min(1).prod(1)
    aux = [
        g,
        logit(geom),
        clear.min(1),
        margin.min(1),
        error.max(1),
        sd[:, 1],
        mean[:, 1],
        abs(mean[:, 1]),
        abs(aim[:, 1] - projected[:, 1]),
        abs(aim[:, 1] - mean[:, 1]),
        abs(mean[:, 1] - x[:, 2:4]),
        abs(mean[:, 1] - x[:, [18, 30]]),
        abs(mean[:, 2] - mean[:, 0]),
        abs(x[:, 4:6]),
        x[:, 12:14].clip(0, 3),
        x[:, 14:16].clip(0, 4),
        x[:, 16:18],
        x[:, :2],
        abs(x[:, 47:49]),
        x[:, 49],
        x[:, 55],
        abs(x[:, 50:52]),
        abs(u[:, 0]),
        x[:, 64],
        x[:, 42:45],
        x[:, 60:62],
        x[:, 65],
    ]
    return np.column_stack(aux).astype("f"), geom


def regressor(n):
    return nn.Sequential(
        nn.Linear(n, 48),
        nn.SiLU(),
        nn.Dropout(0.1),
        nn.Linear(48, 24),
        nn.SiLU(),
        nn.Linear(24, 1),
    )


@lru_cache(maxsize=1)
def model():
    pack = torch.load(FILE, map_location="cpu", weights_only=True)
    networks = []
    for state in pack["nets"]:
        m = regressor(len(pack["mu"]))
        m.load_state_dict(state)
        networks.append(m.eval())
    return pack, networks


def normalize(x, pack):
    return ((torch.from_numpy(x) - pack["mu"]) / pack["sd"]).clamp(-4.0, 4.0)


@torch.no_grad()
def ensemble(networks, x):
    if any(m.training for m in networks):
        raise ValueError("inference requires eval mode")
    return (
        torch.stack([m(x).sigmoid().flatten() for m in networks])
        .mean(0)
        .numpy()
        .astype(float)
    )


@lru_cache(maxsize=1)
def legacy():
    return Forecaster("F")


def predict(x, aux, g, previous=False):
    pack, networks = model()
    z, geom = design(x, aux, g)
    raw = ensemble(networks, normalize(z, pack))
    logits = logit(raw)
    pars = pack["platt"].numpy()
    static = sigmoid(logits * pars[0] + pars[1] + (g - 0.5) * pars[2])
    out = dict(geom=geom, raw=raw, static=static)
    if previous:
        old = np.empty(len(g))
        for j in (0, 1):
            k = g == j
            if k.any():
                old[k] = legacy()(x[k], j)[0][:, 0]
        out["F"] = old
    return out


def forecasts(a, previous=False):
    fired = a["decision"] >= 0
    k, g = np.nonzero(fired)
    p = predict(a["x"][k, g], a["aux"][k, g], g, previous)
    out = {}
    for name, val in p.items():
        out[name] = np.full(fired.shape, 0.5)
        out[name][k, g] = val
    return out
