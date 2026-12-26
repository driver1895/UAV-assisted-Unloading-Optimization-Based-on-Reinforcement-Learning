"""Two-stage finite-horizon action-value policies on the observed gate state."""

from functools import lru_cache
import numpy as np
import torch
from torch import nn
from .options import NUM, RESOURCE
from .preview import DIM as SIZE, encode
from .spec import ROOT

ARMS = (
    "joint",
    "sense",
    "move",
    "add",
    "blind",
    "direct",
    "ppo",
    "eight",
    "ppo81",
    "raw",
)
SUBSETS = {"sense": (0, 3, 6), "move": (0, 1, 2)}
ALL = tuple(range(NUM))


def subset(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return np.asarray(SUBSETS.get(arm, ALL))


def additive(z):
    y = z.reshape(*z.shape[:-1], 3, 3)
    return (
        y.mean(-2, keepdim=True)
        + y.mean(-1, keepdim=True)
        - y.mean((-2, -1), keepdim=True)
    ).reshape(z.shape)


class Head(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.register_buffer("mu", torch.zeros(SIZE))
        self.register_buffer("sd", torch.ones(SIZE))
        self.register_buffer("keep", torch.ones(SIZE))
        if arm == "blind":
            self.keep[RESOURCE] = 0.0
        self.net = nn.Sequential(
            nn.Linear(SIZE, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, NUM * 2 + 1),
        )

    def normalize(self, x):
        self.mu.copy_(x.mean(0))
        self.sd.copy_(x.std(0, unbiased=False).clamp_min(0.03))

    def forward(self, x):
        z = self.net((((x - self.mu) / self.sd).clamp(-5, 5)) * self.keep)
        q = z[..., :NUM]
        if self.arm == "add":
            q = additive(q)
        return q, z[..., NUM : 2 * NUM], z[..., 2 * NUM]


def path(arm, seed):
    return ROOT / "models" / f"{arm}_{seed}.pt"


@lru_cache(maxsize=64)
def restore(arm, seed):
    state = torch.load(path(arm, seed), map_location="cpu", weights_only=True)
    if state["arm"] != arm or state["seed"] != seed:
        raise ValueError("stale model")
    groups = []
    for heads in state["heads"]:
        group = []
        for s in heads:
            h = Head(arm)
            h.load_state_dict(s)
            group.append(h.eval())
        groups.append(group)
    return tuple(groups)


@torch.no_grad()
def infer(group, x):
    if not len(x):
        return np.empty((0, NUM)), np.empty((0, NUM))
    # Pin the reduction width even when the live flight arrives on its own.
    # Batch composition must not change an argmax near a tie.
    size = 256
    raw = torch.from_numpy(encode(x, group[0].arm))
    q, risk = [], []
    for rows in raw.split(size):
        padded = torch.nn.functional.pad(rows, (0, 0, 0, size - len(rows)))
        res = [h(padded) for h in group]
        q.append(torch.stack([r[0] for r in res]).mean(0)[: len(rows)])
        risk.append(
            torch.stack([torch.sigmoid(r[1]) for r in res]).mean(0)[: len(rows)]
        )
    q, risk = torch.cat(q).numpy(), torch.cat(risk).numpy()
    if not np.isfinite(q).all() or not np.isfinite(risk).all():
        raise ValueError("invalid model output")
    return q, risk


class Policy:
    def __init__(self, arm, seed, heads=None):
        self.heads = restore(arm, seed) if heads is None else heads
        self.arm = arm
        self.choices = subset(arm)

    def values(self, g, x):
        return infer(self.heads[g], x)

    def __call__(self, g, x, idx=None):
        q, _ = self.values(g, x)
        return self.choices[q[:, self.choices].argmax(1)]


def select(a, policy):
    """A deployed policy receives only one observed path, never the other outcomes."""
    n = len(a["keys"])
    r = np.arange(n)
    first = np.zeros(n, int)
    second = np.zeros(n, int)
    k = np.flatnonzero(a["t1"] >= 0)
    first[k] = policy(0, a["x1"][k], k)
    k = np.flatnonzero(a["t2"][r, first] >= 0)
    second[k] = policy(1, a["x2"][k, first[k]], k)
    return first, second
