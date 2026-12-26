"""Shared action space and architecture for sampled and counterfactual policies."""

from functools import lru_cache
import numpy as np
import torch
from torch import nn
from ..decision.options import fixed
from ..decision.policy import select
from .control import NAMES, PREVIEW, SIZE
from .spec import ROOT, SEEDS

VALUE = ("joint", "small", "move", "sense", "blind", "no_preview")
SAMPLED = ("ppo_small", "ppo_match", "ppo81")
PENALTY = {"r10": 0.10, "r25": 0.25, "r55": 0.55, "r120": 1.20}
ARMS = (*VALUE, *SAMPLED, *PENALTY, "safe_ppo")
DETERMINISTIC = ("hold", "constant", "fast", "ensemble", "only_drop", "without_drop")
ALL = (*DETERMINISTIC, *VALUE, *SAMPLED)
SUBSETS = {"move": (0, 1, 2), "sense": (0, 3, 6)}
HIDE = {"blind": ("budget", "remaining", "spent", "drop"), "no_preview": PREVIEW}


def allowed(arm):
    if arm not in ARMS:
        raise ValueError("unknown estimator")
    return np.asarray(SUBSETS.get(arm, tuple(range(9))))


class Model(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.register_buffer("mu", torch.zeros(SIZE))
        self.register_buffer("sd", torch.ones(SIZE))
        self.register_buffer("mask", torch.ones(SIZE))
        for f in HIDE.get(arm, ()):
            self.mask[NAMES.index(f)] = 0
        self.net = nn.Sequential(
            nn.Linear(SIZE, 80),
            nn.SiLU(),
            nn.Linear(80, 64),
            nn.SiLU(),
            nn.Linear(64, 19),
        )

    def normalize(self, x):
        self.mu.copy_(x.mean(0))
        self.sd.copy_(x.std(0, unbiased=False).clamp_min(0.04))

    def forward(self, x):
        z = self.net(((x - self.mu) / self.sd).clamp(-5, 5) * self.mask)
        return z[:, :9], z[:, 9:18], z[:, 18]


def path(arm, seed):
    return ROOT / "models" / f"{arm}_{seed}.pt"


@lru_cache(maxsize=56)
def models(arm, seed):
    data = torch.load(path(arm, seed), map_location="cpu", weights_only=True)
    if data["arm"] != arm or data["seed"] != seed:
        raise ValueError("invalid model identity")

    def restore(state):
        net = Model(arm)
        net.load_state_dict(state)
        return net.eval()

    return tuple([restore(s) for s in group] for group in data["models"])


@torch.inference_mode()
def values(nets, x):
    result = []
    for t in torch.from_numpy(x).split(256):
        batch = torch.nn.functional.pad(t, (0, 0, 0, 256 - len(t)))
        z = torch.stack([net(batch)[0] for net in nets]).mean(0)
        result.append(z[: len(t)])
    q = torch.cat(result).numpy()
    if not np.isfinite(q).all():
        raise ValueError("invalid scores")
    return q


class Policy:
    def __init__(self, arm, seed=0):
        self.arm = arm
        if arm in ("ensemble", "only_drop", "without_drop"):
            self.nets = tuple(
                [net for s in SEEDS for net in models("joint", s)[g]] for g in (0, 1)
            )
            self.allowed = allowed("joint")
        else:
            self.allowed = allowed(arm)
            self.nets = models(arm, seed)

    def __call__(self, g, x, k=None):
        q = values(self.nets[g], x)
        choice = self.allowed[q[:, self.allowed].argmax(1)]
        if self.arm in ("only_drop", "without_drop"):
            has_drop = x[:, NAMES.index("drop")] > 0
            return np.where(has_drop == (self.arm == "only_drop"), choice, 0)
        return choice


def controller(arm, seed, constant):
    if arm == "hold":
        return fixed()
    if arm == "fast":
        return fixed(1, 1)
    if arm == "constant":
        return fixed(*constant)
    return Policy(arm, seed)


def actions(a, arm, constant):
    seeds = (0,) if arm in DETERMINISTIC else SEEDS
    ij = np.stack([select(a, controller(arm, s, constant)) for s in seeds])
    return np.broadcast_to(ij, (len(SEEDS), 2, len(a["keys"])))
