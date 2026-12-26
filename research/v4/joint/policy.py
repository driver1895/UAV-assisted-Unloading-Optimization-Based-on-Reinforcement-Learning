"""Two-clock actor. The recurrent visual stem is shared and frozen across factorial arms."""

from copy import deepcopy
import numpy as np
import torch
from torch import nn
from ..dynamic.inputs import features, commitment, H, DIM
from ..conditional.pilot import Pilot, physical
from ..conditional.spec import STD
from .memory import schedule
from .predict import Forecast, timing, weights, IMITATION
from .spec import old

ARMS = ("B", "S", "M", "J")
EXTRA = 8
CONTEXT = H + DIM + EXTRA


def expand(net, width):
    a = net[0]
    newer = nn.Linear(width, a.out_features)
    with torch.no_grad():
        newer.weight.zero_()
        newer.weight[:, : a.in_features].copy_(a.weight)
        newer.bias.copy_(a.bias)
    net[0] = newer
    return net


class Heads(nn.Module):
    """Only the learned timing head produces categorical logits at deployment."""

    def __init__(self, seed):
        super().__init__()
        self.slow = expand(weights(timing(), IMITATION), 20 + H + EXTRA)
        self.fast = expand(deepcopy(old(seed).fast), CONTEXT + 1)
        self.critic = expand(deepcopy(old(seed).critic), CONTEXT)
        with torch.no_grad():
            self.slow[-1].weight.mul_(0.53)
            self.slow[-1].bias.mul_(0.53)
            self.critic[-1].weight[1].copy_(self.critic[-1].weight[0])
            self.critic[-1].bias[1].copy_(self.critic[-1].bias[0])

    def activate(self, arm):
        if arm not in ARMS:
            raise ValueError(arm)
        self.slow.requires_grad_(arm in ("J", "S"))
        self.fast.requires_grad_(arm in ("J", "M"))
        self.critic.requires_grad_(arm != "B")
        return self

    def mean(self, ctx, rem):
        return self.fast(
            torch.cat((ctx[..., : H + DIM], rem[..., None], ctx[..., H + DIM :]), -1)
        )


def sample(o, logits, rng):
    slots = np.full(len(o.active), -1, int)
    if rng is None:
        slots[o.eligible] = logits.argmax(1)
    else:
        # Draw one per lane to preserve pairing if the two policies' event counts differ.
        z = logits.astype(float)
        p = np.exp(z - z.max(1, keepdims=True))
        cdf = np.cumsum(p / p.sum(1, keepdims=True), axis=1)
        cdf[:, -1] = 1.0
        slots[o.eligible] = (rng.random(len(o.active))[o.eligible, None] >= cdf).sum(1)
    return slots


class Actor:
    def __init__(self, seed, heads, n, stable=True):
        self.stem = Pilot(old(seed), stable).model
        self.hidden = None
        self.heads = heads
        self.forecast = Forecast(n)

    @torch.no_grad()
    def step(self, o, rng=None):
        self.forecast.update(o)
        obs, q = self.forecast.view(o, "window")
        x = torch.from_numpy(features(obs))
        state, h = self.stem.encode(
            x[None],
            torch.from_numpy(np.flatnonzero(o.fresh)),
            torch.from_numpy(o.volume),
            self.hidden,
        )
        self.hidden = torch.where(
            torch.from_numpy(o.active)[None, :, None],
            h,
            self.hidden if self.hidden is not None else 0.0,
        )
        extra = torch.from_numpy(
            np.column_stack(
                (
                    np.where(o.known[:, None, None], q, 0.0).reshape(len(x), 6),
                    o.target - obs.target,
                )
            ).astype("f")
        )
        ctx = torch.cat((state[0], extra), 1)
        take = o.eligible
        event = torch.cat((torch.from_numpy(schedule(o)[take]), ctx[take, DIM:]), 1)
        logits = self.heads.slow(event)
        slots = sample(o, logits.numpy(), rng)
        rem = torch.from_numpy(commitment(obs, slots))
        mu = self.heads.mean(ctx, rem)
        raw = mu.numpy().copy()
        if rng is not None:
            raw += rng.standard_normal(raw.shape, dtype=np.float32) * STD
        cmd = physical(obs, raw)
        value = self.heads.critic(ctx)
        return (
            cmd,
            slots,
            (
                ctx,
                rem,
                mu,
                torch.from_numpy(raw),
                value,
                event,
                logits,
                torch.from_numpy(slots),
            ),
        )
