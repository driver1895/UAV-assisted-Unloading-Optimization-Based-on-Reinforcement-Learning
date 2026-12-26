"""Shared recurrent policy. Inference receives Observation, never Fleet or a scene handle."""

from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from .inputs import H, DIM, OFFSET, SCALE, features, commitment
from .env import WAITS
from .control import command, rules, reference

FAST_STD = (0.18, 0.18)
# Forward and vertical latent Gaussians use the same invertible squashing in both
# behavior and updated policies. Their Jacobians cancel in the PPO ratio.


class Navigator(nn.Module):
    """Event-only 3D CNN, 20 Hz belief state, conditional flight and 10 Hz scheduler."""

    def __init__(self, spatial=True):
        super().__init__()
        self.spatial = spatial
        if spatial:
            self.encoder = nn.Sequential(
                nn.Conv3d(2, 8, 3, stride=2, padding=1),
                nn.SiLU(),
                nn.Conv3d(8, 8, 3, stride=2, padding=1),
                nn.SiLU(),
                nn.Flatten(),
                nn.Linear(64, 16),
                nn.Tanh(),
            )
        self.memory = nn.GRU(DIM + (16 if spatial else 0), H)
        self.scheduler = nn.Sequential(
            nn.Linear(H + DIM, 48), nn.Tanh(), nn.Linear(48, len(WAITS))
        )
        self.fast = nn.Sequential(
            nn.Linear(H + DIM + 1, 64), nn.Tanh(), nn.Linear(64, 2)
        )
        self.critic = nn.Sequential(nn.Linear(H + DIM, 48), nn.Tanh(), nn.Linear(48, 2))
        for head in (self.scheduler, self.fast, self.critic):
            nn.init.orthogonal_(head[-1].weight, 0.05)
            nn.init.zeros_(head[-1].bias)

    def encode(self, x, events, volume, hidden=None):
        # x is time-major. events is the flat index in time-major order.
        fused = x
        if self.spatial:
            image = x.new_zeros((x.shape[0] * x.shape[1], 16))
            if len(events):
                image.index_copy_(0, events, self.encoder(volume.float()))
            fused = torch.cat((x, image.reshape(x.shape[0], x.shape[1], 16)), -1)
        mem, h = self.memory(fused, hidden)
        state = torch.cat((x, mem), -1)
        return state, h

    def forward(self, x, events, volume, rem, hidden=None):
        state, h = self.encode(x, events, volume, hidden)
        return (
            self.scheduler(state),
            self.fast(torch.cat((state, rem[..., None]), -1)),
            self.critic(state),
            h,
        )


def load_model(path):
    ck = torch.load(path, weights_only=True, map_location="cpu")
    if ck["schema"] != "dynamic43":
        raise ValueError("wrong checkpoint")
    model = Navigator(ck["spatial"])
    model.load_state_dict(ck["model"])
    return model.eval()


@dataclass
class Decision:
    slots: np.ndarray
    cmd: np.ndarray
    x: np.ndarray
    motion: np.ndarray
    raw: np.ndarray
    rem: np.ndarray
    logits: np.ndarray
    mu: np.ndarray
    values: np.ndarray


class Pilot:
    def __init__(self, model, schedule="learned", motion="learned", seed=None):
        self.model = model
        self.schedule = schedule
        self.motion = motion
        self.rng = None if seed is None else np.random.default_rng(seed)
        self.motion_rng = self.rng
        self.hidden = None

    @property
    def spatial(self):
        return self.model is not None and self.model.spatial

    def take(self, indices):
        if self.rng is not None:
            raise ValueError(
                "use deterministic evaluation policies for counterfactual rollouts"
            )
        child = Pilot(self.model, self.schedule, self.motion)
        if self.hidden is not None:
            child.hidden = self.hidden[:, indices].clone()
        return child

    @torch.no_grad()
    def decide(self, o, override=None):
        n = len(o.time)
        x = features(o)
        if self.model is not None:
            events = torch.from_numpy(np.flatnonzero(o.fresh))
            volume = torch.from_numpy(o.volume) if self.spatial else None
            state, h = self.model.encode(
                torch.from_numpy(x)[None], events, volume, self.hidden
            )
            keep = torch.from_numpy(o.active)[None, :, None]
            self.hidden = torch.where(
                keep, h, self.hidden if self.hidden is not None else 0.0
            )
            state = state[0]
            logits = self.model.scheduler(state).numpy()
            values = self.model.critic(state).numpy()
        else:
            logits = np.zeros((n, len(WAITS)), np.float32)
            values = np.zeros((n, 2), np.float32)
        if override is not None:
            slots = np.where(o.eligible, override, -1)
        elif self.schedule == "learned":
            if self.model is None:
                raise ValueError("learned schedule requires weights")
            if self.rng is None:
                choice = logits.argmax(1)
            else:
                weights = np.exp(logits - logits.max(1, keepdims=True))
                cdf = weights.cumsum(1)
                choice = (
                    (self.rng.random(n)[:, None] * cdf[:, -1:] > cdf)
                    .sum(1)
                    .clip(max=len(WAITS) - 1)
                )
            slots = np.where(o.eligible, choice, -1)
        else:
            slots = rules(o, self.schedule)
        rem = commitment(o, slots)
        if self.model is not None:
            mu = self.model.fast(
                torch.cat((state, torch.from_numpy(rem)[:, None]), -1)
            ).numpy()
        else:
            mu = np.zeros((n, 2), np.float32)
        raw = mu.copy()
        if self.motion == "learned":
            if self.model is None:
                raise ValueError("learned movement requires weights")
            if self.rng is not None:
                raw += (
                    self.motion_rng.standard_normal(mu.shape, dtype=np.float32)
                    * FAST_STD
                )
            motion = OFFSET + SCALE * np.tanh(raw)
        else:
            motion = reference(o, self.motion)
        cmd = command(o, motion)
        return Decision(slots, cmd, x, motion, raw, rem, logits, mu, values)
