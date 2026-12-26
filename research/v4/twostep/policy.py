"""Only causal feature vectors enter the controller. Independent logits for the three decisions."""

from functools import lru_cache
import numpy as np
import torch
from torch import nn
from ..timing.control import PRE, POST, geometry
from .world import WAIT, ROOT
from .physics import SLOT, SPEED, NOMINAL

INPUTS = ("dist", "vx", "vy", "vz", "capture_age", "tilt_x", "tilt_y", "front_time")
PAIRS = (
    "have",
    "count",
    "quality",
    "age",
    "velocity",
    "delta",
    "mean",
    "scale",
    "innovation",
    "first_shift",
)
LEARNED = ("cf", "ppo")
ARMS = (
    "parent",
    "late",
    "geometry",
    "ppo",
    "cf",
    "sense",
    "motion",
    "no_gain",
    "no_revision",
    "no_speed",
)
DIMS = (9, 6, 9)


def encode(x, stage):
    names = POST if stage == 2 else PRE
    if (
        stage not in (0, 1, 2)
        or x.ndim != 2
        or x.shape[1] != len(names)
        or not np.isfinite(x).all()
    ):
        raise ValueError("bad observation")

    def extract(key):
        return x[:, names.index(key)]

    keys = (*INPUTS, *(k + "_" + u for k in PAIRS for u in ("y", "z")))
    base = [extract(k) for k in keys]
    if stage < 2:
        wait = WAIT if stage else WAIT[SLOT[::3]]
        slack = extract("front_time") - extract("service_estimate")
        for h in wait:
            base.extend(
                [
                    (slack - h).clip(-0.3, 1.0),
                    (extract("dist") - extract("vx") * h).clip(0.75, 3.2),
                ]
            )
        base.extend([extract("y"), extract("z")])
    else:
        for u in ("y", "z"):
            gap = extract("old_" + u) - extract(u)
            innovation = extract("innovation_delta_" + u)
            base.extend(
                [
                    innovation,
                    gap,
                    extract("new_" + u),
                    extract("authority_" + u),
                    innovation * gap,
                    abs(innovation),
                ]
            )
    return np.column_stack(base).astype("f")


def early(x, site, speed):
    t = (x[:, PRE.index("dist")].astype(float) - site) / SPEED[speed]
    return 3 * np.abs(t[:, None] - WAIT[SLOT[::3]]).argmin(1) + speed


def rule(x, stage, cfg):
    d, s, q, h, g = cfg
    if stage == 0:
        return early(x, d, s)
    if stage == 1:
        return geometry(x, q, h)
    return np.full(len(x), g, int)


class Head(nn.Module):
    def __init__(self, x, stage):
        super().__init__()
        self.register_buffer("mu", x.mean(0))
        self.register_buffer("sd", x.std(0, unbiased=False).clamp_min(0.03))
        self.net = nn.Sequential(
            nn.Linear(x.shape[1], 64),
            nn.SiLU(),
            nn.Linear(64, 48),
            nn.SiLU(),
            nn.Linear(48, DIMS[stage] + 1),
        )

    def forward(self, x):
        v = self.net(((x - self.mu) / self.sd).clip(-5.0, 5.0))
        return v[:, :-1], v[:, -1]


def file(kind, seed):
    return ROOT / "models" / f"{kind}_{seed}.pt"


@lru_cache(maxsize=16)
def weights(kind, seed):
    d = torch.load(file(kind, seed), weights_only=True, map_location="cpu")
    if d["kind"] != kind or d["seed"] != seed:
        raise ValueError("invalid parameters")
    return [
        {k: v.numpy().astype(float) for k, v in state.items()} for state in d["states"]
    ]


def infer(x, stage, kind, seed):
    state = weights(kind, seed)[stage]
    z = ((encode(x, stage) - state["mu"]) / state["sd"]).clip(-5.0, 5.0)
    for j in (0, 2, 4):
        z = (
            np.einsum("ij,kj->ik", z, state[f"net.{j}.weight"], optimize=False)
            + state[f"net.{j}.bias"]
        )
        if j < 4:
            z = z / (1 + np.exp(-z))
    if not np.isfinite(z).all():
        raise ValueError("nonfinite policy")
    return z[:, :-1].argmax(1)


class Agent:
    def __init__(self, arm, seed, cfg):
        if arm not in ARMS[2:]:
            raise ValueError("not a two-stage method")
        self.arm, self.seed, self.cfg = arm, seed, cfg

    def choose(self, x, stage):
        if not len(x):
            return np.empty(0, int)
        m = self.arm
        if (
            m == "geometry"
            or (m == "motion" and stage == 1)
            or (m == "sense" and stage == 2)
            or (m == "no_revision" and stage == 1)
        ):
            return rule(x, stage, self.cfg)
        if m == "no_gain" and stage == 2:
            return np.full(len(x), NOMINAL, int)
        j = infer(x, stage, "ppo" if m == "ppo" else "cf", self.seed)
        if stage == 0:
            if m == "no_speed":
                return j // 3 * 3 + 1
            if m in ("motion", "sense"):
                g = rule(x, 0, self.cfg)
                return (g // 3 * 3 + j % 3) if m == "motion" else (j // 3 * 3 + g % 3)
        return j
