"""Online heads see the prefix before the request and the actual delivery afterwards."""

from functools import lru_cache
import numpy as np
import torch
from torch import nn
from .control import PRE, POST, authority, geometry
from .spec import WAIT, ROOT, GAINS

CF = ("joint", "schedule", "plain", "direct")
PPO = ("ppo36", "ppo108")
LEARNED = CF + PPO
VARIANTS = ("grid", "gain_only", "cf_time", "immediate_gain")
FIXED = ("parent", "ignore", "nominal", "immediate", "fixed", "geometry", "best_pair")
METHODS = FIXED + LEARNED + VARIANTS


def inputs(x, stage, arm):
    z = x.astype("f", copy=True)
    if stage == 1:
        if arm == "plain":
            z[:, -3:] = 0
        return z

    def col(k):
        return z[:, PRE.index(k), None].astype(float)

    lead = col("front_time") - WAIT - col("service_estimate")
    d = col("dist") - WAIT * col("vx").clip(1.5, 3.0)
    extra = np.concatenate((lead, d, authority(lead).reshape(len(x), -1)), 1)
    if arm == "plain":
        extra[:] = 0
        z[:, -2:] = 0
    return np.column_stack((z, extra)).astype("f")


class Net(nn.Module):
    def __init__(self, stage):
        super().__init__()
        n = len(PRE) + 24 if stage == 0 else len(POST)
        self.register_buffer("mu", torch.zeros(n))
        self.register_buffer("sd", torch.ones(n))
        self.body = nn.Sequential(
            nn.Linear(n, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 7 if stage == 0 else 6),
        )

    def normalize(self, t):
        self.mu.copy_(t.mean(0))
        self.sd.copy_(t.std(0, unbiased=False).clamp_min(0.04))

    def forward(self, x):
        z = self.body(((x - self.mu) / self.sd).clip(-5, 5))
        return z[:, :-1], z[:, -1]


def path(arm, s):
    return ROOT / "models" / f"{arm}_{s}.pt"


@lru_cache(maxsize=50)
def restore(arm, s):
    obj = torch.load(path(arm, s), map_location="cpu", weights_only=True)
    if obj["arm"] != arm or obj["seed"] != s:
        raise ValueError("wrong model")

    def load(g, state):
        m = Net(g)
        m.load_state_dict(state)
        return m.eval()

    return tuple(
        [load(g, state) for state in group] for g, group in enumerate(obj["nets"])
    )


@torch.inference_mode()
def values(group, z):
    scores = []
    for t in torch.from_numpy(z).split(256):
        x = nn.functional.pad(t, (0, 0, 0, 256 - len(t)))
        q = torch.stack([net(x)[0] for net in group]).mean(0)
        scores.append(q[: len(t)])
    q = torch.cat(scores).numpy()
    if not np.isfinite(q).all():
        raise ValueError("nonfinite value")
    return q


def refine(q, grid=False):
    # Only a proposal. Actual off-grid returns are computed by a fresh physical integration.
    j = q.argmax(1)
    out = GAINS[j]
    if grid:
        return out
    k = np.flatnonzero((j > 0) & (j < 4))
    left, mid, right = (q[k, j[k] + d].astype(float) for d in (-1, 0, 1))
    curvature = 2 * mid - left - right
    out[k] += 0.25 * ((right - left) / np.maximum(curvature, 1e-6)).clip(-1, 1)
    return out


class Policy:
    def __init__(self, arm, seed, config):
        if arm not in METHODS or arm == "parent":
            raise ValueError("not a final-slot policy")
        self.arm, self.cfg = arm, config
        self.source = "joint" if arm in VARIANTS else arm
        if self.source in LEARNED:
            self.nets = restore(self.source, seed)

    def schedule(self, x):
        arm = self.arm
        if arm == "nominal":
            return x[:, PRE.index("nominal")].astype(int)
        if arm in ("geometry", "gain_only", "ignore"):
            return geometry(x, *self.cfg["geometry"])
        if arm in ("immediate", "immediate_gain", "fixed", "best_pair"):
            j = {
                "immediate": 0,
                "immediate_gain": 0,
                "fixed": self.cfg["fixed"],
                "best_pair": self.cfg["pair"][0],
            }[arm]
            return np.full(len(x), j, int)
        return values(self.nets[0], inputs(x, 0, self.source)).argmax(1)

    def respond(self, x):
        arm = self.arm
        if arm in FIXED or arm in ("schedule", "cf_time"):
            k = (
                0.0
                if arm == "ignore"
                else (self.cfg["pair"][1] if arm == "best_pair" else 1.0)
            )
            return np.full(len(x), k)
        q = values(self.nets[1], inputs(x, 1, self.source))
        if self.source in PPO:
            return 2 / (1 + np.exp(-q[:, 0].clip(-5, 5).astype(float)))
        return refine(q, arm == "grid")


def choose(a, agent):
    i = agent.schedule(a["x1"])
    t = a["post"][np.arange(len(i)), i, 0]
    k = np.flatnonzero(t >= 0)
    g = np.zeros(len(i))
    if len(k):
        g[k] = agent.respond(a["x2"][k, i[k]])
    return i, g
