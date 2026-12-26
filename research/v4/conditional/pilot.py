"""CPU actors with a shared fixed appointment policy. GPU use is confined to the learner."""

import numpy as np
import torch
from torch import nn
from ..dynamic.policy import Navigator, load_model
from ..dynamic.control import command
from ..dynamic.inputs import features, commitment, OFFSET, SCALE
from ..braking.collect import FixedEncoder
from .spec import initial, SCHEMA, STD


def network(seed):
    old = load_model(initial(seed))
    model = Navigator(True)
    model.load_state_dict(old.state_dict())
    head = model.fast[-1]
    extra = nn.Linear(head.in_features, 3)
    with torch.no_grad():
        extra.weight.zero_()
        extra.bias.zero_()
        extra.weight[:2].copy_(head.weight)
        extra.bias[:2].copy_(head.bias)
    model.fast[-1] = extra
    model.scheduler.requires_grad_(False)
    return model


def read(path, seed, arm, step, profile):
    ck = torch.load(path, weights_only=True, map_location="cpu")
    tag = (ck["schema"], ck["seed"], ck["arm"], ck["update"], ck["profile"])
    if tag != (SCHEMA, seed, arm, step, profile.name):
        raise ValueError(f"wrong motion checkpoint {tag}")
    model = network(seed)
    model.load_state_dict(ck["model"])
    return model.eval()


def physical(o, raw):
    # The same clipping limits as the earlier geometric lateral command.
    move = OFFSET + SCALE * np.tanh(raw[:, :2])
    cmd = command(o, move)
    cmd[:, 1] = (cmd[:, 1] + 1.35 * np.tanh(raw[:, 2])).clip(-1.45, 1.45)
    return cmd


class Pilot:
    """No ground-truth argument. A fresh object owns a single recurrent history."""

    def __init__(self, model, stable=True):
        self.model = model
        self.hidden = None
        # Pad sparse encoder inputs to a constant width at evaluation without
        # changing the checkpoint signature or mutating the shared model.
        if stable and not isinstance(model.encoder, FixedEncoder):
            from copy import copy

            self.model = copy(model)
            self.model._modules = model._modules.copy()
            self.model.encoder = FixedEncoder(model.encoder)

    def take(self, index):
        p = Pilot(self.model, False)
        if self.hidden is not None:
            p.hidden = self.hidden[:, index].clone()
        return p

    @torch.no_grad()
    def step(self, o, slots, rng=None):
        x = features(o)
        events = torch.from_numpy(np.flatnonzero(o.fresh))
        image = torch.from_numpy(o.volume)
        state, h = self.model.encode(
            torch.from_numpy(x)[None], events, image, self.hidden
        )
        self.hidden = torch.where(
            torch.from_numpy(o.active)[None, :, None],
            h,
            self.hidden if self.hidden is not None else 0.0,
        )
        rem = commitment(o, slots)
        inp = torch.cat((state[0], torch.from_numpy(rem)[:, None]), 1)
        mu = self.model.fast(inp).numpy()
        raw = mu.copy()
        if rng is not None:
            raw += rng.standard_normal(mu.shape, dtype=np.float32) * STD
        value = self.model.critic(state[0])[:, 0].numpy()
        return physical(o, raw), (x, rem, mu, raw, value)
