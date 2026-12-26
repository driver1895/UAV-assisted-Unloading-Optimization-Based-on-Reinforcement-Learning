"""Finite-horizon offline RL. Hold out complete worlds when backing up a learned next action."""

import numpy as np
import torch
from torch.nn import functional as F
from ..conditional.cost import severity
from .options import NUM
from .policy import Head, subset, infer
from .preview import encode


def utility(a):
    c = severity(a["status"], a["speed"])
    return (
        (a["status"] == 1).astype(float)
        + 0.10 * (a["passed"] >= 1)
        - 0.32 * c
        - 0.010 * a["shots"]
        - 0.015 * a["work"] / 200
        - 0.004 * a["ticks"] / 200
    ).astype("f")


def folds(n, seed):
    return np.random.default_rng([49113, seed]).permutation(n) % 2


def fit(x, y, failure, arm, allowed, seed, epochs=12):
    torch.manual_seed(seed)
    net = Head(arm)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.005)
    x = torch.from_numpy(encode(x, arm))
    y = torch.from_numpy(np.ascontiguousarray(y[:, allowed], dtype="f"))
    fail = torch.from_numpy(np.ascontiguousarray(failure[:, allowed], dtype="f"))
    allowed = torch.from_numpy(np.asarray(allowed, dtype=np.int64))
    net.normalize(x)
    logs = []
    for epoch in range(epochs):
        if epoch == int(epochs * 0.75):
            opt.param_groups[0]["lr"] *= 0.35
        losses = []
        for idx in torch.randperm(len(x)).split(512):
            q, logits, v = net(x[idx])
            q = q[:, allowed]
            logits = logits[:, allowed]
            target = y[idx]
            # Center at the within-world mean. Common easy/hard layout effects cancel.
            if arm == "direct":
                eps = q - target
            else:
                diff = q - target
                eps = diff - diff.mean(1, keepdim=True)
            advantage = eps.square().mean()
            prob = F.binary_cross_entropy_with_logits(logits, fail[idx])
            loss = advantage + 0.045 * prob + 0.025 * F.mse_loss(v, target.mean(1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            losses.append(
                torch.stack((loss.detach(), advantage.detach(), prob.detach()))
            )
        logs.append(torch.stack(losses).mean(0).tolist())
    return net.eval(), logs


def backup(a, arm, seed, epochs=12):
    allow = subset(arm)
    n = len(a["keys"])
    y = utility(a)
    fail = (a["status"] != 1).astype("f")
    group = folds(n, seed)
    has = (a["t2"] >= 0) & np.isin(np.arange(NUM), allow)[None, :]
    next_action = np.zeros((n, NUM), int)
    second = []
    logs = []
    for f in range(2):
        tr = has & (group != f)[:, None]
        va = has & (group == f)[:, None]
        net, h = fit(
            a["x2"][tr], y[tr], fail[tr], arm, allow, 4911000 + seed * 10 + f, epochs
        )
        second.append(net)
        rv = infer([net], a["x2"][va])[0]
        next_action[va] = allow[rv[:, allow].argmax(1)]
        logs.append(
            dict(
                stage=f"second_{f}",
                n=int(tr.sum()),
                held_out=int(va.sum()),
                loss=h[-1][0],
                advantage=h[-1][1],
                bce=h[-1][2],
            )
        )
    k = a["t1"] >= 0
    r = np.arange(n)[:, None], np.arange(NUM)[None, :], next_action
    first, h = fit(
        a["x1"][k], y[r][k], fail[r][k], arm, allow, 4911000 + seed * 10 + 2, epochs
    )
    logs.append(
        dict(
            stage="first",
            n=int(k.sum()),
            held_out=0,
            loss=h[-1][0],
            advantage=h[-1][1],
            bce=h[-1][2],
        )
    )
    return ([first], second), logs


def surrogate(logits, actions, old_log, advantage):
    logp = logits.log_softmax(-1)
    delta = logp.gather(1, actions[:, None])[:, 0] - old_log
    ratio = delta.exp()
    pg = torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
    entropy = -(logp * logp.exp()).sum(1)
    return -pg.mean(), entropy.mean(), ((ratio - 1) - delta).mean()


def ppo(a, seed, epochs=12):
    """Ordinary on-policy Monte Carlo PPO. Only gathered rewards enter the update."""
    torch.manual_seed(4912000 + seed)
    x = [torch.from_numpy(encode(a[k], "ppo")) for k in ("x1", "x2")]
    has = [torch.from_numpy(a["t1"] >= 0), torch.from_numpy(a["t2"] >= 0)]
    heads = [Head("ppo"), Head("ppo")]
    heads[0].normalize(x[0][has[0]])
    stage_two_ready = False
    # Do not use unseen rewards, alternatives or action labels for normalization.
    target = torch.from_numpy(utility(a))
    params = list(heads[0].parameters()) + list(heads[1].parameters())
    opt = torch.optim.Adam(params, lr=0.002)
    logs = []
    n = len(target)
    for epoch in range(epochs):
        trace = []
        for ids in torch.randperm(n).split(512):
            with torch.no_grad():
                batch = []
                path = (ids,)
                for g in (0, 1):
                    s = x[g][path]
                    available = has[g][path]
                    if g == 1 and not stage_two_ready and available.any():
                        heads[1].normalize(s[available])
                        stage_two_ready = True
                    z, _, v = heads[g](s)
                    policy = torch.distributions.Categorical(logits=z)
                    pick = policy.sample()
                    pick = torch.where(available, pick, 0)
                    batch.append((s, available, pick, policy.log_prob(pick), v))
                    path += (pick,)
                r = target[path]
            for _ in range(3):
                loss = 0.0
                for g, (s, k, pick, old_log, base) in enumerate(batch):
                    if not k.any():
                        continue
                    z, _, v = heads[g](s[k])
                    adv = r[k] - base[k]
                    adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(0.01)
                    pg, entropy, kl = surrogate(z, pick[k], old_log[k], adv)
                    loss = loss + pg + 0.45 * F.mse_loss(v, r[k]) - 0.009 * entropy
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                opt.step()
            trace.append([loss.item(), kl.item(), entropy.item(), r.mean().item()])
        loss, kl, entropy, reward = np.mean(trace, axis=0)
        logs.append(
            dict(
                stage="ppo",
                epoch=epoch + 1,
                n=n,
                loss=float(loss),
                kl=float(kl),
                entropy=float(entropy),
                reward=float(reward),
            )
        )
    return tuple([h.eval()] for h in heads), logs
