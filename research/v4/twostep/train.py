"""Offline backward induction with disjoint layout folds, plus on-policy categorical PPO."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import torch
from torch import nn
import numpy as np
from ..dynamic.train import atomic
from ..window.score import write
from .world import SEEDS, ROOT, HERE, sha
from .geometry import target
from .data import LOCK, file as table, read, check
from .policy import Head, encode, LEARNED, file

UPDATES = 128
BATCH = 1024
EPOCHS = (20, 14, 8)


def identity():
    return {
        f.name: sha(f)
        for f in (
            LOCK,
            table("train"),
            HERE / "train.py",
            HERE / "policy.py",
            HERE / "geometry.py",
        )
    }


def tensors(a):
    x = []
    for j, k in enumerate(("x1", "x2", "x3")):
        v = a[k]
        z = encode(v.reshape(-1, v.shape[-1]), j)
        x.append(torch.from_numpy(z.reshape(*v.shape[:-1], -1)))
    valid = [
        torch.ones(len(a["row"]), dtype=torch.bool),
        torch.from_numpy(a["t2"] >= 0),
        torch.from_numpy(a["use"] >= 0),
    ]
    return x, valid, torch.from_numpy(target(a))


def qfit(x, y, stage):
    model = Head(x, stage)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02)
    # Each row gets a common value target and action deviations around that value.
    for epoch in range(EPOCHS[stage]):
        if epoch == int(0.75 * EPOCHS[stage]):
            opt.param_groups[0]["lr"] *= 0.25
        for r in torch.randperm(len(x)).split(512):
            q, v = model(x[r])
            d = q - y[r]
            loss = (d - d.mean(1, keepdim=True)).square().mean() + 0.05 * (
                v - y[r].mean(1)
            ).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
    return model.eval()


@torch.no_grad()
def take(model, x, y):
    q = torch.cat([model(v)[0] for v in x.split(4096)])
    return y.gather(1, q.argmax(1, keepdim=True)).squeeze(1)


def folds(n, seed):
    rng = np.random.default_rng([49610, seed])
    z = rng.permutation(n) % 3
    for i in range(3):
        yield tuple(
            torch.from_numpy(np.flatnonzero(z == j))
            for j in (i, (i + 1) % 3, (i + 2) % 3)
        )


def cf(x, ok, y, seed):
    # A trains the response, B trains the last appointment, C receives the backup.
    # Rotate for all roots. Neither head used for C has fitted on C's descendants.
    n = len(y)
    y2 = y[..., 4].clone()
    y1 = torch.empty_like(y2[..., 0])
    for a, b, c in folds(n, seed):
        ma = ok[2][a]
        response = qfit(x[2][a][ma], y[a][ma], 2)
        for r in (b, c):
            m = ok[2][r]
            temp = y[r, ..., 4].clone()
            temp[m] = take(response, x[2][r][m], y[r][m])
            if r is b:
                valid = ok[1][b]
                schedule = qfit(x[1][b][valid], temp[valid], 1)
            else:
                y2[c] = temp
                valid = ok[1][c]
                backed = temp[..., 0].clone()
                backed[valid] = take(schedule, x[1][c][valid], temp[valid])
                y1[c] = backed
    final = [
        qfit(x[0], y1, 0),
        qfit(x[1][ok[1]], y2[ok[1]], 1),
        qfit(x[2][ok[2]], y[ok[2]], 2),
    ]
    labels = n * 9 + int(ok[1].sum()) * 6 + int(ok[2].sum()) * 9
    return final, dict(rollouts=0, action_targets=labels, returns=float(y1.mean()))


def ppo(x, ok, y, seed):
    # Feature moments from one uniform rollout per layout; no unchosen outcome is read.
    n = len(y)
    r = torch.arange(n)
    a = torch.randint(9, (n,))
    b = torch.randint(6, (n,))
    start = [x[0], x[1][r, a][ok[1][r, a]], x[2][r, a, b][ok[2][r, a, b]]]
    models = nn.ModuleList(Head(v, j) for j, v in enumerate(start))
    opt = torch.optim.Adam(models.parameters(), lr=0.002, eps=1e-5)
    returns = []
    decisions = 0
    for u in range(UPDATES):
        with torch.no_grad():
            path = [torch.randint(n, (BATCH,))]
            batch = []
            for j, model in enumerate(models):
                pos = tuple(path)
                valid = ok[j][pos]
                o = x[j][pos]
                logits, value = model(o)
                logp = logits.log_softmax(-1)
                chosen = torch.multinomial(logp.exp(), 1).squeeze(1)
                batch.append(
                    (
                        o[valid],
                        chosen[valid],
                        logp.gather(1, chosen[:, None])[valid, 0],
                        value[valid],
                        valid,
                    )
                )
                path.append(chosen)
                decisions += int(valid.sum())
            reward = y[tuple(path)]
            returns.append(float(reward.mean()))
        opt.param_groups[0]["lr"] = 0.002 * (1 - 0.85 * u / UPDATES)
        for _ in range(4):
            loss = 0.0
            for model, (o, c, old, v, valid) in zip(models, batch, strict=True):
                if not len(o):
                    continue
                adv = reward[valid] - v
                adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-4)
                logits, critic = model(o)
                logp = logits.log_softmax(-1)
                ratio = (logp.gather(1, c[:, None]).squeeze(1) - old).exp()
                gain = torch.minimum(ratio * adv, ratio.clip(0.8, 1.2) * adv)
                entropy = -(logp.exp() * logp).sum(1)
                loss = (
                    loss
                    + (
                        0.5 * (critic - reward[valid]).square() - gain - 0.01 * entropy
                    ).sum()
                    / BATCH
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(models.parameters(), 0.7, error_if_nonfinite=True)
            opt.step()
    return list(models.eval()), dict(
        rollouts=BATCH * UPDATES,
        action_targets=decisions,
        returns=float(np.mean(returns[-16:])),
    )


def worker(job):
    kind, seed = job
    torch.set_num_threads(1)
    torch.manual_seed(49620 + seed)
    t = perf_counter()
    _, a = read("train")
    x, m, y = tensors(a)
    models, info = {"ppo": ppo, "cf": cf}[kind](x, m, y, seed)
    stats = dict(
        kind=kind, seed=seed, layouts=len(y), seconds=perf_counter() - t, **info
    )
    atomic(
        dict(
            sources=identity(),
            states=[z.state_dict() for z in models],
            kind=kind,
            seed=seed,
            stats=stats,
        ),
        file(kind, seed),
    )
    print(kind, seed, round(stats["seconds"], 2), flush=True)
    return stats


def main(workers):
    check()
    if (ROOT / "lock.json").exists():
        raise FileExistsError("controllers already frozen")
    (ROOT / "models").mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(worker, [(kind, s) for s in SEEDS for kind in LEARNED]))
    write("train.csv", rows, ROOT)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    main(p.parse_args().workers)
