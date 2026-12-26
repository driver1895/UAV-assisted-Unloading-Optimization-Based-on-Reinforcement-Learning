"""Multi-horizon tracker. Recompute the bank only on delivery, never between frames."""

from dataclasses import replace
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from ..dynamic.scene import GOAL
from .memory import Track
from .spec import ROOT

GRID = np.linspace(-1.0, 1.0, 17, dtype=np.float32)
HORIZONS = np.arange(13) * 0.2
WIDTH = 2 + len(GRID)
WEIGHTS = ROOT / "forecast.pt"
IMITATION = ROOT / "timing.pt"


class Regressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mu", torch.zeros(42))
        self.register_buffer("sd", torch.ones(42))
        self.net = nn.Sequential(
            nn.Linear(42, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, len(HORIZONS) * 2 * WIDTH),
        )

    def forward(self, x):
        v = self.net(((x - self.mu) / self.sd).clip(-5, 5)).reshape(
            len(x), len(HORIZONS), 2, WIDTH
        )
        return v[..., 0], 0.04 + torch.nn.functional.softplus(v[..., 1]), v[..., 2:]


def timing():
    return nn.Sequential(
        nn.Linear(20, 64), nn.Tanh(), nn.Linear(64, 48), nn.Tanh(), nn.Linear(48, 6)
    )


def weights(net, path):
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return net.eval()


@lru_cache(maxsize=1)
def decoder():
    return weights(Regressor(), WEIGHTS)


def aim(mean, p):
    # Mild quadratic regularization resolves flat clearance curves in favor of the mean.
    score = p - 0.12 * (GRID - mean[..., None]) ** 2
    prob = np.exp((score - score.max(-1, keepdims=True)) / 0.035)
    return (prob * GRID).sum(-1) / prob.sum(-1)


class Forecast:
    def __init__(self, n, net=None):
        self.track = Track(n)
        self.net = decoder() if net is None else net
        self.bank = np.zeros((n, len(HORIZONS), 2, 3), np.float32)
        self.bank[:, :, :, 1] = 0.65

    @torch.no_grad()
    def update(self, o):
        k = self.track.observe(o)
        if len(k):
            x = torch.from_numpy(self.track.features(o, k))
            mean, sd, logit = self.net(x)
            self.bank[k, :, :, 0] = mean.numpy().clip(-1.2, 1.2)
            self.bank[k, :, :, 1] = sd.numpy()
            self.bank[k, :, :, 2] = aim(mean.numpy(), torch.sigmoid(logit).numpy())

    def at(self, t, k=None):
        if k is None:
            k = np.arange(len(self.bank))
        idx = np.clip((t - self.track.stamp[k]) / 0.2, 0, len(HORIZONS) - 1)
        j = np.minimum(idx.astype(int), len(HORIZONS) - 2)
        lo = self.bank[k, j]
        return lo + (idx - j)[:, None, None] * (self.bank[k, j + 1] - lo)

    def view(self, o, mode):
        values = self.at(o.time + o.eta)
        target = target_for(o, mode, values)
        return replace(o, target=target), values


def target_for(o, mode, values):
    if mode == "prior":
        return o.target
    if mode == "center":
        return np.broadcast_to(GOAL[1:], o.target.shape).copy()
    if mode == "shrink":
        return GOAL[1:] + 0.5 * (o.target - GOAL[1:])
    if mode not in ("mean", "window", "blend"):
        raise ValueError(mode)
    delta = values[:, :, 2 if mode == "window" else 0]
    pred = np.where(o.available, delta, 0.0) + GOAL[1:]
    if mode == "blend":
        pred = 0.65 * pred + 0.35 * o.target
    return pred
