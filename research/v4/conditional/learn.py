"""Full-episode PPO on the 20 Hz clock. Only complete recurrent sequences are batched."""

from dataclasses import dataclass
import numpy as np
import torch
from ..dynamic.scene import HZ
from ..dynamic.learning import standardize
from ..braking.safety import terminal
from .cost import severity, surrogate, risk
from .pilot import Pilot
from .spec import ALPHA, STD, TOL
from .world import episode


@dataclass
class Dual:
    multiplier: float = 1.0
    eta: float = 0.5

    def update(self, success, reference, quantile):
        # The current sample cannot influence its own objective.
        self.multiplier = float(
            np.clip(self.multiplier + 4.0 * (reference - TOL - success), 0.0, 8.0)
        )
        self.eta = float(0.75 * self.eta + 0.25 * quantile)


def gae(reward, live, v):
    """Gamma=1, lambda=.99. Never bootstrap beyond the last live state."""
    if not live[0].all() or ((~live[:-1]) & live[1:]).any():
        raise ValueError("expected unsplit, complete trajectories")
    target = np.zeros_like(v)
    adv = following = 0.0
    for j in reversed(range(len(v))):
        adv = np.where(live[j], reward[j] + following - v[j] + 0.99 * adv, 0.0)
        target[j] = np.where(live[j], v[j] + adv, 0.0)
        following = np.where(live[j], v[j], 0.0)
    return target


def collect(e, model, rng, dual=None):
    ep = episode(e)
    agent = Pilot(model, stable=False)
    data = []
    images = []
    while (e.status == 0).any():
        o = ep.observe()
        slots = ep.slots(o)
        cmd, record = agent.step(o, slots, rng)
        before = e.ticks.copy()
        busy = e.work.copy()
        passed = e.passed.copy()
        e.step(cmd, slots)
        done = o.active & (e.status != 0)
        reward = (
            0.2 * (e.passed - passed)
            - 0.003 * (e.ticks - before) / HZ
            - 0.005 * (e.work - busy) / HZ
        )
        reward += done * (e.status == 1)
        if dual is not None and done.any():
            z = severity(e.status[done], np.linalg.norm(e.pose[done, 3:6], axis=1))
            reward[done] += dual.multiplier * (
                (e.status[done] == 1).astype(float) - 0.5
            ) - 0.8 * surrogate(z, dual.eta)
        if not np.isfinite(reward).all() or (reward[~o.active] != 0.0).any():
            raise ValueError("invalid or post-terminal reward")
        data.append((*record, o.active, o.fresh, reward))
        if len(o.volume):
            images.append(o.volume)
    x, rem, mu, raw, v, live, fresh, r = map(np.stack, zip(*data))
    t = terminal(e)
    cost = severity(t["status"], t["speed"])
    target = gae(r, live, v)
    index = np.flatnonzero(fresh)
    volume = np.concatenate(images)
    if len(index) != len(volume):
        raise ValueError("unmatched visual events")
    if dual is None:
        expected = (
            0.2 * e.passed + (e.status == 1) - (0.003 * e.ticks + 0.005 * e.work) / HZ
        )
    else:
        expected = (
            0.2 * e.passed
            + (e.status == 1)
            - (0.003 * e.ticks + 0.005 * e.work) / HZ
            + dual.multiplier * ((e.status == 1).astype(float) - 0.5)
            - 0.8 * surrogate(cost, dual.eta)
        )
    np.testing.assert_allclose(r.sum(0), expected, atol=1.0e-7, rtol=0)
    stats = dict(
        flights=int(e.n),
        steps=int(live.sum()),
        success=float((t["status"] == 1).mean()),
        timeout=int((e.status == 4).sum()),
        shots=float(e.spent.mean()),
        risk=float(risk(cost)),
        quantile=float(np.quantile(cost, 1 - ALPHA)),
        reward=float(r.sum(0).mean()),
    )
    return tuple(
        torch.from_numpy(a) for a in (x, index, volume, rem, mu, raw, v, live, target)
    ), stats


def log_ratio(old, raw, mean):
    std = old.new_tensor(STD)
    return (((raw - old).square() - (raw - mean).square()) / (2 * std.square())).sum(-1)


def optimize(net, opt, data, device, epochs=3):
    x, idx, img, rem, old, raw, value, live, target = (v.to(device) for v in data)
    adv = standardize((target - value)[live])
    old, raw = old[live], raw[live]
    applied = 0
    for epoch in range(epochs):
        states, _ = net.encode(x, idx, img)
        joint = torch.cat((states, rem[..., None]), dim=-1)
        mu = net.fast(joint)[live]
        critic = net.critic(states)[..., 0][live]
        delta = log_ratio(old, raw, mu)
        if epoch == 0:
            err = float(
                max(
                    delta.detach().abs().max().item(),
                    (critic.detach() - value[live]).abs().max().item(),
                )
            )
            if not np.isfinite(err) or err > 1.0e-3:
                raise ValueError(f"on-policy probability or value mismatch {err}")
        ratio = delta.exp()
        kl = float((ratio.detach() - 1 - delta.detach()).mean())
        if not np.isfinite(kl):
            raise ValueError("nonfinite policy divergence")
        if kl > 0.025:
            break
        actor = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
        mse = (critic - target[live]).square().mean()
        loss = actor + 0.35 * mse
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 0.7, error_if_nonfinite=True
        )
        opt.step()
        applied += 1
    if applied == 0:
        raise RuntimeError("no applied optimizer update")
    return dict(
        loss=loss.item(),
        mse=mse.item(),
        kl=kl,
        epochs=applied,
        grad=float(norm.item()),
        parity=err,
        clip=float(((ratio.detach() - 1).abs() > 0.2).float().mean()),
    )
