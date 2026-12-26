"""On-policy traversal and mission-level outcomes, with no counterfactual search at inference."""

import numpy as np
from .physics import NOMINAL
from .policy import Agent


def apply(b, a, choice):
    i, j, g = choice.T
    r = np.arange(len(i))
    alive = a["t2"][r, i] >= 0
    q = np.where(alive, j, 0)
    seen = a["use"][r, i, q] >= 0
    h = np.where(seen, g, NOMINAL)
    if not (
        (i >= 0)
        & (i < 9)
        & (alive == (j >= 0))
        & (seen == (g >= 0))
        & (j < 6)
        & (g < 9)
    ).all():
        raise ValueError("invalid policy path")
    v = {k: y.copy() for k, y in b.items()}
    for k in v:
        v[k][a["row"]] = a[k][r, i, q, h] if a[k].ndim == 4 else a[k][r, i, q]
    times = np.column_stack((a["t1"], a["t2"][r, i], a["use"][r, i, q]))
    return v, times


def act(b, a, arm, seed, cfg):
    agent = Agent(arm, seed, cfg)
    i = agent.choose(a["x1"], 0)
    r = np.arange(len(i))
    k = r[a["t2"][r, i] >= 0]
    j = np.full(len(r), -1, int)
    j[k] = agent.choose(a["x2"][k, i[k]], 1)
    k = k[a["use"][k, i[k], j[k]] >= 0]
    g = np.full(len(r), -1, int)
    g[k] = agent.choose(a["x3"][k, i[k], j[k]], 2)
    choice = np.column_stack((i, j, g)).astype("i1")
    v, times = apply(b, a, choice)
    return v, choice, times
