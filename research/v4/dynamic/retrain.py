"""Equal-budget target-domain fine tuning for the timing head, motion head and both."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .campaign import SEEDS
from .evaluate import read_csv
from .height import Correction
from .learning import collect, ppo, step_optimizer
from .policy import load_model
from .study import ROOT
from .target_world import Episode, curriculum, mixed
from .train import atomic, write_csv

ARMS = ("M", "S", "J")
CHECKPOINTS = (16, 32, 48, 64)


def folder(root, seed):
    return root / "target_models" / f"s{seed}"


def store_weights(path, model, arm, step, seed):
    atomic(
        dict(
            model=model.state_dict(),
            schema="dynamic43",
            spatial=True,
            config=dict(arm=arm, seed=seed),
            update=step,
        ),
        path,
    )


def collect_target(net, corrector, batch, engine, seed, fixed):
    ep = Episode(mixed(batch, engine), corrector, fixed)
    return collect(ep.fleet.cases, net, seed=seed, engine=engine, episode=ep)


@torch.no_grad()
def examples(net, corrector, items, engine):
    b, stats = collect_target(net, corrector, items, engine, None, True)
    x, idx, img, _ = b.select(torch.arange(len(items)))
    states, _ = net.encode(x, idx, img)
    take = b.slot >= 0
    return states[take], b.slot[take], stats


def warm_start(job):
    root, seed, engine, resume = job
    torch.set_num_threads(1)
    torch.manual_seed(46100 + seed)
    dest = folder(root, seed)
    dest.mkdir(exist_ok=True, parents=True)
    if resume and (dest / "warm.pt").is_file() and (dest / "warm.csv").is_file():
        return "warm", seed, "existing"
    net = load_model(root / "models" / "motion" / f"s{seed}" / "policy.pt")
    corrector = Correction(root / "height.npz")
    inputs = []
    targets = []
    log = []
    for batch in curriculum("warm", seed):
        x, y, row = examples(net, corrector, batch, engine)
        inputs.append(x)
        targets.append(y)
        log.append(row)
    x = torch.cat(inputs)
    y = torch.cat(targets)
    assert int(y.numel()) == sum(int(r["events"]) for r in log)
    opt = torch.optim.Adam(net.scheduler.parameters(), lr=0.003)
    with torch.no_grad():
        before = (net.scheduler(x).argmax(1) == y).float().mean().item()
    for _ in range(24):
        for k in torch.randperm(len(x)).split(256):
            z = net.scheduler(x[k])
            loss = F.cross_entropy(z, y[k], label_smoothing=0.04)
            step_optimizer(net.scheduler, opt, loss)
    with torch.no_grad():
        after = (net.scheduler(x).argmax(1) == y).float().mean().item()
    # Training-set classification is a diagnostic, never the rollout score.
    write_csv(
        dest / "warm.csv",
        [
            dict(
                train=seed,
                episodes=sum(r["episodes"] for r in log),
                steps=sum(r["steps"] for r in log),
                events=len(x),
                train_accuracy_before=before,
                train_accuracy_after=after,
            )
        ],
    )
    store_weights(dest / "warm.pt", net, "warm", 0, seed)
    return "warm", seed, round(before, 4), round(after, 4)


def optimizer(model, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    model.train()
    for name, param in model.named_parameters():
        module = name.split(".")[0]
        active = (
            arm == "J"
            or (arm == "S" and module in ("scheduler", "critic"))
            or (arm == "M" and module != "scheduler")
        )
        param.requires_grad_(active)
    return torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=0.00015
    )


def train_one(job):
    root, seed, arm, engine, resume = job
    torch.set_num_threads(1)
    torch.manual_seed(47600 + seed)
    dest = folder(root, seed)
    summary = dest / f"{arm}.csv"
    start = 0
    log = []
    if resume:
        log = read_csv(summary) if summary.is_file() else []
        start = len(log)
        if start not in (0, *CHECKPOINTS):
            raise ValueError("unexpected checkpoint boundary")
        if start == CHECKPOINTS[-1]:
            return arm, seed, "existing"
    net = load_model(dest / "warm.pt")
    opt = optimizer(net, arm)
    corrector = Correction(root / "height.npz")
    if start:
        if start != int(log[-1]["update"]):
            raise ValueError("check the training log")
        pack = torch.load(
            dest / f"{arm}_resume.pt", map_location="cpu", weights_only=True
        )
        if pack["update"] != start:
            raise ValueError("optimizer and training log differ")
        net.load_state_dict(pack["net"])
        opt.load_state_dict(pack["opt"])
        torch.set_rng_state(pack["rng"])
    for i, batch in enumerate(curriculum("train", seed)):
        if i < start:
            continue
        t = perf_counter()
        b, stat = collect_target(
            net, corrector, batch, engine, 872000 + seed * 100 + i, arm == "M"
        )
        collect_s = perf_counter() - t
        info = ppo(
            net, opt, b, aux=0.0, learn_schedule=arm != "M", learn_motion=arm != "S"
        )
        log.append(
            dict(
                train=seed,
                model=arm,
                update=i + 1,
                **stat,
                **info,
                collect_s=collect_s,
                wall=perf_counter() - t,
            )
        )
        if i + 1 in CHECKPOINTS:
            store_weights(dest / f"{arm}_{i + 1}.pt", net, arm, i + 1, seed)
            atomic(
                dict(
                    update=i + 1,
                    net=net.state_dict(),
                    opt=opt.state_dict(),
                    rng=torch.get_rng_state(),
                ),
                dest / f"{arm}_resume.pt",
            )
            write_csv(summary, log)
            print(
                "update",
                arm,
                seed,
                i + 1,
                "/",
                CHECKPOINTS[-1],
                "episodes",
                (i + 1) * 96,
                flush=True,
            )
    return arm, seed, len(log)


def combine(root):
    logs = []
    warm = []
    for seed in SEEDS:
        p = folder(root, seed)
        warm.extend(read_csv(p / "warm.csv"))
        for arm in ARMS:
            data = read_csv(p / f"{arm}.csv")
            assert [int(row["update"]) for row in data] == list(range(1, 65))
            assert all(
                int(r["episodes"]) == 96
                and float(r["parity"]) <= 1e-3
                and np.isfinite(float(r["loss"]))
                for r in data
            )
            logs.extend(data)
    write_csv(root / "target_warm.csv", warm)
    write_csv(root / "target_training.csv", logs)


def campaign(root, engine, workers, resume):
    if not (root / "height.npz").exists():
        raise ValueError("missing frozen motion and height estimators")
    with ProcessPoolExecutor(workers) as pool:
        for result in pool.map(
            warm_start, [(root, seed, engine, resume) for seed in SEEDS]
        ):
            print(result, flush=True)
        for result in pool.map(
            train_one,
            [(root, seed, arm, engine, resume) for seed in SEEDS for arm in ARMS],
        ):
            print(result, flush=True)
    combine(root)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--engine", choices=("auto", "python", "native"), default="auto")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if (a.out / "target_models").exists() and not a.resume:
        p.error("use a fresh output or resume existing target training")
    campaign(a.out, a.engine, a.workers, a.resume)
