"""Full-flight collection; sparse SMDP advantages; conditional factored PPO updates."""

from dataclasses import dataclass
import numpy as np
import torch
from ..dynamic.learning import returns, standardize
from ..dynamic.scene import HZ
from ..braking.safety import terminal
from ..conditional.learn import log_ratio
from ..conditional.cost import severity, risk
from ..conditional.world import episode
from .policy import Actor


@dataclass
class Batch:
    context: torch.Tensor
    rem: torch.Tensor
    mu: torch.Tensor
    raw: torch.Tensor
    value: torch.Tensor
    state: torch.Tensor
    logits: torch.Tensor
    slots: torch.Tensor
    mask: torch.Tensor
    target: torch.Tensor


def collect(e, seed, heads, rng):
    pilot = Actor(seed, heads, e.n, stable=False)
    ep = episode(e)
    steps = []
    rewards = []
    active = []
    while (e.status == 0).any():
        o = ep.observe()
        cmd, slots, step = pilot.step(o, rng)
        t, w, p = e.ticks.copy(), e.work.copy(), e.passed.copy()
        e.step(cmd, slots)
        done = o.active & (e.status != 0)
        r = 0.2 * (e.passed - p) - (0.003 * (e.ticks - t) + 0.005 * (e.work - w)) / HZ
        if done.any():
            cost = severity(e.status[done], np.linalg.norm(e.pose[done, 3:6], axis=1))
            r[done] += (e.status[done] == 1) - 0.16 * cost
        if not np.isfinite(r).all() or r[~o.active].any():
            raise ValueError("invalid reward")
        steps.append(step)
        rewards.append(r)
        active.append(o.active)
    y = terminal(e)
    c = severity(y["status"], y["speed"])
    reward = np.stack(rewards)
    expected = (
        0.2 * e.passed
        + (e.status == 1)
        - (0.003 * e.ticks + 0.005 * e.work) / HZ
        - 0.16 * c
    )
    np.testing.assert_allclose(reward.sum(0), expected, atol=1e-7, rtol=0)
    live = np.stack(active)
    ctx, rem, mu, raw, value, state, logits, slots = [
        (torch.cat if j in (5, 6) else torch.stack)(col)
        for j, col in enumerate(zip(*steps))
    ]
    events = slots.numpy() >= 0
    if not events.any() or (events & ~live).any() or len(state) != events.sum():
        raise ValueError("bad slow event mask")
    target = returns(reward, live, events, value.numpy())
    b = Batch(
        ctx[live],
        rem[live],
        mu[live],
        raw[live],
        value[live],
        state,
        logits,
        slots[events],
        torch.from_numpy(events[live]),
        torch.from_numpy(target[live]),
    )
    return b, dict(
        n=int(e.n),
        fast=int(live.sum()),
        events=int(events.sum()),
        success=float(np.mean(e.status == 1)),
        risk=float(risk(c)),
        shots=float(e.spent.mean()),
        expired=float(e.expired.mean()),
        return_mean=float(expected.mean()),
    )


def logp(logits, slots):
    return torch.log_softmax(logits, -1).gather(1, slots[:, None]).squeeze(1)


def clipped(delta, adv):
    ratio = delta.exp()
    loss = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
    return (
        loss,
        float((ratio - 1 - delta).detach().mean()),
        float(((ratio - 1).abs() > 0.2).float().mean()),
    )


def optimizer(net):
    return torch.optim.Adam(
        [
            dict(params=net.slow.parameters(), lr=0.00028),
            dict(params=net.fast.parameters(), lr=0.00014),
            dict(params=net.critic.parameters(), lr=0.0012),
        ],
        eps=1e-5,
    )


def update(net, opt, data, device, arm, epochs=4):
    if arm not in ("S", "M", "J"):
        raise ValueError(arm)
    x = Batch(**{k: v.to(device) for k, v in vars(data).items()})
    mf = x.mask
    adv_fast = standardize((x.target - x.value)[:, 0])
    adv_slow = standardize((x.target - x.value)[mf, 1])
    fast, slow = arm in ("M", "J"), arm in ("S", "J")
    old = logp(x.logits, x.slots)
    applied = 0
    for epoch in range(epochs):
        mu = net.mean(x.context, x.rem)
        v = net.critic(x.context)
        z = net.slow(x.state)
        df = log_ratio(x.mu, x.raw, mu)
        ds = logp(z, x.slots) - old
        if epoch == 0:
            parity = max(
                float(a.detach().abs().max())
                for a in (df, ds, v - x.value, z - x.logits)
            )
            if not np.isfinite(parity) or parity > 1e-3:
                raise RuntimeError(f"policy parity failed {parity}")
        lf, kf, cf = clipped(df, adv_fast)
        ls, ks, cs = clipped(ds, adv_slow)
        if max(kf, ks) > 0.022:
            break
        vf = (v[:, 0] - x.target[:, 0]).square().mean()
        vs = (v[mf, 1] - x.target[mf, 1]).square().mean()
        entropy = -(z.softmax(-1) * z.log_softmax(-1)).sum(-1).mean()
        loss = 0.4 * (vf + vs) + fast * lf + slow * (ls - 0.006 * entropy)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        applied += 1
    if not applied:
        raise ValueError("no update")
    return dict(
        loss=float(loss.detach()),
        entropy=float(entropy.detach()),
        fast_kl=kf,
        slow_kl=ks,
        fast_clip=cf,
        slow_clip=cs,
        parity=parity,
        grad=float(norm),
        epochs=applied,
    )
