"""Whole-episode recurrent learning. One physical reward stream, two policy clocks."""

from dataclasses import dataclass
import numpy as np
import torch
from torch.nn import functional as F
from .env import Fleet, WAITS
from .control import reference, rules
from .policy import OFFSET, SCALE, FAST_STD, Pilot
from .scene import HZ


def returns(rewards, live, events, values, lam=0.99, gamma=1.0):
    """Two GAE paths. On a non-event, accumulate reward but never bootstrap slow values.

    Backwards recursion stores the return until the next *actual* action.
    Terminal and censored lanes have no bootstrap. Only complete rollouts are used.
    """
    t, n = rewards.shape
    out = np.zeros_like(values)
    for head, mask in enumerate((live, events)):
        r = np.zeros(n)
        k = np.zeros(n, np.int32)
        later = np.zeros(n)
        advantage = np.zeros(n)
        for i in range(t - 1, -1, -1):
            r = np.where(live[i], rewards[i] + gamma * r, 0.0)
            k += live[i]
            take = mask[i]
            v = values[i, :, head]
            td = r + gamma**k * later - v
            a = td + (gamma * lam) ** k * advantage
            out[i, :, head] = np.where(take, v + a, 0.0)
            advantage = np.where(take, a, advantage)
            later = np.where(take, v, later)
            k[take] = 0
            r[take] = 0.0
    return out


@dataclass
class Rollout:
    x: torch.Tensor
    image: torch.Tensor
    index: torch.Tensor
    rem: torch.Tensor
    live: torch.Tensor
    slot: torch.Tensor
    raw: torch.Tensor
    mean: torch.Tensor
    logits: torch.Tensor
    values: torch.Tensor
    target: torch.Tensor
    teach_move: torch.Tensor
    teach_slot: torch.Tensor

    def select(self, lanes):
        selected = self.index[:, lanes]
        where = selected.flatten().nonzero().flatten()
        image = self.image[selected.flatten()[where] - 1] if len(self.image) else None
        return self.x[:, lanes], where, image, self.rem[:, lanes]


def collect(
    cases,
    model,
    *,
    seed,
    schedule="learned",
    motion="learned",
    imitation=False,
    spatial=True,
    engine="auto",
    episode=None,
):
    """Teacher data may mix decision times. PPO rollouts are strictly on-policy."""
    e = Fleet(cases, engine, spatial) if episode is None else episode.fleet
    if episode is not None and (imitation or list(cases) != e.cases):
        raise ValueError("custom PPO episode and case order must agree")
    pilot = Pilot(model, schedule, motion, None if imitation else seed)
    if episode is not None and seed is not None:
        # Match Gaussian innovations even when one group bypasses sampling
        # the categorical head. The original training path is unchanged.
        pilot.motion_rng = np.random.default_rng([135, seed])
    rng = np.random.default_rng(seed)
    mixture = rng.random(len(cases))
    data = []
    volumes = []
    while np.any(e.status == 0):
        o = e.observe() if episode is None else episode.observe()
        teach_move = reference(o)
        teach_slot = rules(o, "track")
        override = None if episode is None else episode.slots(o)
        if imitation:
            # Diverse views and disturbed flight are used only to train on recovery states.
            override = np.where(
                mixture < 0.60,
                teach_slot,
                np.where(
                    mixture < 0.80,
                    rules(o, "budget"),
                    rng.integers(len(WAITS), size=e.n),
                ),
            )
        d = pilot.decide(o, override)
        if imitation:
            d.cmd[:, 2] += rng.normal(0.0, 0.22, e.n)
            d.cmd[:, 0] = np.where(
                o.xyz[:, 0] < 16.5,
                np.maximum(0.9, d.cmd[:, 0] + (mixture - 0.5) * 0.75),
                d.cmd[:, 0],
            )
        before = e.ticks.copy()
        work = e.work.copy()
        passed = e.passed.copy()
        e.step(d.cmd, d.slots)
        ended = o.active & (e.status != 0)
        reward = 0.4 * (e.passed - passed) + 0.015 * (e.pose[:, 0] - o.xyz[:, 0])
        reward += ended * np.choose(e.status, [0.0, 1.0, -0.8, -0.8, -0.2])
        reward -= 0.025 * (e.ticks - before) / HZ + 0.02 * (e.work - work) / HZ
        data.append(
            (
                d.x,
                d.rem,
                o.active,
                d.slots,
                d.raw,
                d.mu,
                d.logits,
                d.values,
                reward,
                o.fresh,
                teach_move,
                teach_slot,
            )
        )
        if spatial and len(o.volume):
            volumes.append(o.volume)
    (
        x,
        rem,
        live,
        slot,
        raw,
        mean,
        logits,
        values,
        rewards,
        fresh,
        teach_move,
        teach_slot,
    ) = map(np.stack, zip(*data))
    target = returns(rewards, live, slot >= 0, values)
    index = fresh.ravel().astype(np.int64).cumsum().reshape(live.shape) * fresh
    image = np.concatenate(volumes) if volumes else np.empty(0, np.uint8)
    pack = Rollout(
        *(
            torch.from_numpy(v)
            for v in (
                x,
                image,
                index,
                rem,
                live,
                slot.astype(np.int64),
                raw,
                mean,
                logits,
                values,
                target,
                teach_move.astype(np.float32),
                teach_slot.astype(np.int64),
            )
        )
    )
    return pack, dict(
        episodes=e.n,
        steps=int(live.sum()),
        events=int((slot >= 0).sum()),
        success=int((e.status == 1).sum()),
        unsafe=int(np.isin(e.status, [2, 3]).sum()),
        shots=float(e.spent.mean()),
        busy=float(e.work.mean() / HZ),
        passed=float(e.passed.mean()),
    )


def supervision(batch, lanes, logits, mean):
    valid = batch.live[:, lanes]
    teacher = batch.teach_slot[:, lanes]
    events = (teacher >= 0) & valid
    action = torch.as_tensor(OFFSET) + torch.as_tensor(SCALE) * mean.tanh()
    # Normalize speed errors in m/s. Vertical tracking matters at every step.
    mse = F.mse_loss(action[valid], batch.teach_move[:, lanes][valid])
    ce = F.cross_entropy(logits[events], teacher[events])
    return mse, ce


def step_optimizer(model, opt, loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.7, error_if_nonfinite=True)
    opt.step()


def imitate(model, opt, batch, epochs=8, batch_size=24):
    n = batch.live.shape[1]
    for _ in range(epochs):
        for lanes in torch.randperm(n).split(batch_size):
            logits, mu, _, _ = model(*batch.select(lanes))
            mse, ce = supervision(batch, lanes, logits, mu)
            step_optimizer(model, opt, 4 * mse + ce)
    return dict(mse=mse.item(), ce=ce.item())


def clipped(r, adv):
    ratio = r.exp()
    return -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()


def standardize(x):
    return (x - x.mean()) / (x.std(unbiased=False) + 1e-6)


def ppo(model, opt, b, aux=0.0, learn_schedule=True, learn_motion=True, epochs=3):
    live = b.live
    events = b.slot >= 0
    lanes = torch.arange(live.shape[1])
    args = b.select(lanes)
    af = standardize((b.target - b.values)[:, :, 0][live])
    av = standardize((b.target - b.values)[:, :, 1][events])
    old_dist = torch.distributions.Categorical(logits=b.logits[events])
    old = old_dist.log_prob(b.slot[events])
    std = torch.tensor(FAST_STD)
    applied = 0
    for epoch in range(epochs):
        logits, mu, v, _ = model(*args)
        dist = torch.distributions.Categorical(logits=logits[events])
        slow = dist.log_prob(b.slot[events]) - old
        fast = (
            ((b.raw[live] - b.mean[live]) ** 2 - (b.raw[live] - mu[live]) ** 2)
            / (2 * std**2)
        ).sum(-1)
        if epoch == 0:
            mismatch = max(
                fast.abs().max().item(),
                slow.abs().max().item(),
                (v[live] - b.values[live]).abs().max().item(),
            )
            if mismatch > 1e-3:
                raise RuntimeError(f"rollout/optimization mismatch {mismatch}")
        kl_m, kl_s = [(d.exp() - 1 - d).mean().item() for d in (fast, slow)]
        if (learn_motion and kl_m > 0.025) or (learn_schedule and kl_s > 0.025):
            break
        vf = (v[:, :, 0][live] - b.target[:, :, 0][live]).square().mean()
        vs = (v[:, :, 1][events] - b.target[:, :, 1][events]).square().mean()
        loss = clipped(fast, af) + 0.35 * vf if learn_motion else 0.0
        if learn_schedule:
            loss = loss + clipped(slow, av) + 0.35 * vs - 0.004 * dist.entropy().mean()
        if aux:
            mse, ce = supervision(b, lanes, logits, mu)
            loss += aux * (
                (mse if learn_motion else 0.0) + (0.2 * ce if learn_schedule else 0.0)
            )
        step_optimizer(model, opt, loss)
        applied += 1
    return dict(
        loss=loss.item(),
        kl_motion=kl_m,
        kl_schedule=kl_s,
        updates=applied,
        parity=mismatch,
    )
