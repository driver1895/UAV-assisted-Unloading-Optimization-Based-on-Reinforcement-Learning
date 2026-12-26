"""Paired finite-horizon option learning versus on-policy sampled PPO."""

from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from ..decision.learn import utility, surrogate, folds
from ..decision.evaluate import reachable
from .policy import Model, values, allowed, PENALTY
from ..conditional.cost import severity, surrogate as tail_proxy

SMALL = 3200


def build(x, y, failure, arm, seed, epochs=14):
    torch.manual_seed(seed)
    choices = allowed(arm)
    m = Model(arm)
    opt = torch.optim.AdamW(m.parameters(), lr=0.003, weight_decay=0.005)
    x = torch.from_numpy(x)
    target = torch.from_numpy(y[:, choices].copy())
    fail = torch.from_numpy(failure[:, choices].astype("f"))
    m.normalize(x)
    for epoch in range(epochs):
        if epoch == 10:
            opt.param_groups[0]["lr"] *= 0.35
        for i in torch.randperm(len(x)).split(512):
            q, p, v = m(x[i])
            diff = q[:, choices] - target[i]
            # Matched outcome centering suppresses exogenous motion and service difficulty.
            error = (diff - diff.mean(1, keepdim=True)).square().mean()
            loss = (
                error
                + 0.045 * F.binary_cross_entropy_with_logits(p[:, choices], fail[i])
                + 0.025 * F.mse_loss(v, target[i].mean(1))
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
    return m.eval()


def count(a, choices):
    first = a["t1"] >= 0
    valid = (a["t2"][:, choices] >= 0) & (first[:, None] | (choices == 0))
    return int(len(first) + (len(choices) - 1) * (first.sum() + valid.sum()))


def adjusted(a, penalty):
    if not penalty:
        return utility(a)
    cost = severity(a["status"], a["speed"])
    # A fixed reference for the hinge throughout training. Evaluate actual CVaR separately.
    eta = float(np.quantile(cost[:, 0, 0], 0.8))
    return (utility(a) - penalty * tail_proxy(cost, eta)).astype("f")


def backup(a, arm, seed):
    start = perf_counter()
    if arm == "small":
        a = {k: v[:SMALL] for k, v in a.items()}
    choices = allowed(arm)
    score = adjusted(a, PENALTY.get(arm, 0.0))
    fail = a["status"] != 1
    n = len(a["keys"])
    fold = folds(n, seed)
    active = a["t1"] >= 0
    j = np.arange(9)[None, :]
    live = (a["t2"] >= 0) & np.isin(j, choices) & (active[:, None] | (j == 0))
    next_action = np.zeros((n, 9), int)
    heads = []
    for f in range(2):
        train = live & (fold != f)[:, None]
        test = live & (fold == f)[:, None]
        net = build(
            a["x2"][train], score[train], fail[train], arm, 492200 + seed * 10 + f
        )
        q = values([net], a["x2"][test])
        next_action[test] = choices[q[:, choices].argmax(1)]
        heads.append(net)
    index = np.arange(n)[:, None], j, next_action
    first = build(
        a["x1"][active],
        score[index][active],
        fail[index][active],
        arm,
        492202 + seed * 10,
    )
    return dict(
        models=[[first.state_dict()], [h.state_dict() for h in heads]],
        info=dict(
            seconds=perf_counter() - start,
            worlds=n,
            queries=count(a, choices),
            steps=14,
        ),
    )


def sampled(a, seed, emit, penalty=0.0):
    # Only visited continuations may enter normalization, loss and gradient updates.
    torch.manual_seed(492300 + seed)
    start = perf_counter()
    n = len(a["keys"])
    stops = [
        (reachable({k: v[:SMALL] for k, v in a.items()}), "ppo_small"),
        (reachable(a), "ppo_match"),
        (81 * n, "ppo81"),
    ]
    x = [torch.from_numpy(a[k]) for k in ("x1", "x2")]
    has = [torch.from_numpy(a[k] >= 0) for k in ("t1", "t2")]
    target = torch.from_numpy(adjusted(a, penalty))
    heads = [Model("ppo81") for _ in range(2)]
    heads[0].normalize(x[0][has[0]])
    ready = False
    params = [p for h in heads for p in h.parameters()]
    opt = torch.optim.Adam(params, lr=0.002)
    done = 0
    steps = 0
    while stops:
        order = torch.randperm(n)
        j = 0
        while j < n and stops:
            stop, arm = stops[0]
            ids = order[j : j + min(512, stop - done)]
            j += len(ids)
            with torch.no_grad():
                steps_data = []
                path = (ids,)
                for g in (0, 1):
                    obs = x[g][path]
                    valid = has[g][path]
                    if g == 1 and not ready and valid.any():
                        heads[g].normalize(obs[valid])
                        ready = True
                    z, _, v = heads[g](obs)
                    pi = torch.distributions.Categorical(logits=z)
                    pick = torch.where(valid, pi.sample(), 0)
                    steps_data.append((obs, valid, pick, pi.log_prob(pick), v))
                    path += (pick,)
                r = target[path]
            for _ in range(3):
                terms = []
                for g, (obs, k, pick, logp, base) in enumerate(steps_data):
                    if not k.any():
                        continue
                    z, _, v = heads[g](obs[k])
                    adv = r[k] - base[k]
                    adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(0.01)
                    pg, entropy, _ = surrogate(z, pick[k], logp[k], adv)
                    terms.append(pg + 0.45 * F.mse_loss(v, r[k]) - 0.009 * entropy)
                if terms:
                    opt.zero_grad(set_to_none=True)
                    sum(terms).backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                    opt.step()
            steps += 1
            done += len(ids)
            if done == stop:
                emit(
                    arm,
                    dict(
                        models=[[h.state_dict()] for h in heads],
                        info=dict(
                            seconds=perf_counter() - start,
                            worlds=n,
                            queries=done,
                            steps=steps,
                        ),
                    ),
                )
                stops.pop(0)
