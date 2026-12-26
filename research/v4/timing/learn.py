"""Cross-fitted paired return loss and a sampled continuous-action PPO comparison."""

import numpy as np
import torch
from torch.nn import functional as F
from ..conditional.cost import severity
from .policy import Net, inputs, values, refine


def utility(status, speed, ticks, work):
    return (
        (status == 1).astype(float)
        - 0.45 * severity(status, speed)
        - 0.004 * ticks / 200
        - 0.015 * work / 200
    ).astype("f")


def score(a):
    return utility(a["status"], a["speed"], a["ticks"], a["work"][..., None])


def returned(y, work):
    return utility(y[..., 0], y[..., 2], y[..., 1], work)


def fit(stage, x, y, seed, direct):
    torch.manual_seed(seed)
    m = Net(stage)
    x = torch.from_numpy(x)
    y = torch.from_numpy(y)
    m.normalize(x)
    opt = torch.optim.AdamW(m.parameters(), lr=0.003, weight_decay=0.005)
    for epoch in range(12):
        if epoch == 9:
            opt.param_groups[0]["lr"] *= 0.35
        for i in torch.randperm(len(x)).split(512):
            q, v = m(x[i])
            d = q - y[i]
            if not direct:
                d = d - d.mean(1, keepdim=True)
            loss = d.square().mean() + 0.025 * F.mse_loss(v, y[i].mean(1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
    return m.eval()


def train_cf(a, sim, arm, s):
    n = len(a["row"])
    table = score(a)
    live = a["post"][:, :, 0] >= 0
    seed = 49310 + 10 * s
    groups = []
    y = table[:, :, 2].copy()
    if arm != "schedule":
        fold = np.random.default_rng(seed).permutation(n) % 2
        for f in (0, 1):
            train = live & (fold != f)[:, None]
            test = live & (fold == f)[:, None]
            net = fit(
                1,
                inputs(a["x2"][train], 1, arm),
                table[train],
                seed + f,
                arm == "direct",
            )
            groups.append(net)
            q = values([net], inputs(a["x2"][test], 1, arm))
            r, j = np.nonzero(test)
            # Held-out decisions are actually rolled out, including non-grid gains.
            res = sim.simulate(r, j, refine(q))
            y[test] = returned(res, a["work"][test])
    head = fit(0, inputs(a["x1"], 0, arm), y, seed + 2, arm == "direct")
    extra = int(live.sum())
    queries = 6 * n if arm == "schedule" else 30 * n + extra
    return ([head], groups), queries


def distribution(g, z):
    if g == 0:
        return torch.distributions.Categorical(logits=z)
    # The logit transformation is fixed so its Jacobian cancels in the PPO ratio.
    return torch.distributions.Normal(
        z[:, 0].clip(-5, 5), z[:, 1].clip(-1.8, 0.4).exp()
    )


def train_ppo(a, sim, s, emit):
    torch.manual_seed(49370 + s)
    nets = [Net(0), Net(1)]
    n = len(a["row"])
    x = torch.from_numpy(inputs(a["x1"], 0, "ppo"))
    after = torch.from_numpy(inputs(a["x2"], 1, "ppo"))
    live = torch.from_numpy(a["post"][:, :, 0] >= 0)
    nets[0].normalize(x)
    init = False
    params = list(nets[0].parameters()) + list(nets[1].parameters())
    opt = torch.optim.Adam(params, lr=0.002)
    for epoch in range(108):
        if epoch == 81:
            opt.param_groups[0]["lr"] *= 0.4
        for rows in torch.randperm(n).split(512):
            with torch.no_grad():
                batch = []
                pick = None
                gain = np.zeros(len(rows))
                for g in (0, 1):
                    if g == 0:
                        k = torch.ones(len(rows), dtype=torch.bool)
                        state = x[rows]
                    else:
                        k = live[rows, pick]
                        if not k.any():
                            continue
                        state = after[rows[k], pick[k]]
                        if not init:
                            nets[1].normalize(state)
                            init = True
                    z, v = nets[g](state)
                    pi = distribution(g, z)
                    draw = pi.sample()
                    if g == 0:
                        pick = draw
                    else:
                        gain[k.numpy()] = 2 * torch.sigmoid(draw).numpy()
                    batch.append((g, state, draw, pi.log_prob(draw), v, k))
                r, j = rows.numpy(), pick.numpy()
                y = sim.simulate(r, j, gain)
                target = torch.from_numpy(returned(y, a["work"][r, j]))
            for _ in range(3):
                loss = 0.0
                for g, state, draw, logp, v, k in batch:
                    z, value = nets[g](state)
                    pi = distribution(g, z)
                    ratio = (pi.log_prob(draw) - logp).clamp(-12, 12).exp()
                    adv = target[k] - v
                    adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(0.01)
                    clipped = torch.minimum(ratio * adv, ratio.clip(0.8, 1.2) * adv)
                    loss = (
                        loss
                        - clipped.mean()
                        + 0.45 * F.mse_loss(value, target[k])
                        - (0.008 if g == 0 else 0.002) * pi.entropy().mean()
                    )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                opt.step()
        if epoch + 1 in (36, 108):
            emit(f"ppo{epoch + 1}", ([nets[0]], [nets[1]]), n * (epoch + 1))
