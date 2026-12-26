"""Fit one controller per initialization and ablation, with no policy tuning on target families."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import argparse
import time
import numpy as np
import torch
from ..window.score import write
from ..conditional.cost import severity, risk
from .policy import Policy, ARMS, select, path
from .spec import SEEDS, ROOT, sha
from .archive import read, pack, file
from .learn import ppo, backup

PRIMARY = tuple(k for k in ARMS if k != "eight")


def source(arm):
    return "eight" if arm == "eight" else "train"


@lru_cache(maxsize=3)
def signature(split):
    files = [
        Path(__file__).with_name(k + ".py")
        for k in ("learn", "policy", "preview", "train")
    ]
    files += [file(split), ROOT / "learning.md"]
    return {p.name: sha(p) for p in files}


def verify(arm, seed):
    model = torch.load(path(arm, seed), map_location="cpu", weights_only=True)
    if (
        model["arm"] != arm
        or model["seed"] != seed
        or model["inputs"] != signature(source(arm))
    ):
        raise ValueError("inconsistent estimator")
    return model


def fit(job):
    torch.set_num_threads(1)
    arm, s = job
    split = source(arm)
    a = read(split)
    t = time.perf_counter()
    if arm.startswith("ppo"):
        epochs = 81 if arm == "ppo81" else 12
        heads, logs = ppo(a, s, epochs)
    else:
        epochs = 12
        heads, logs = backup(a, arm, s, epochs)
    elapsed = time.perf_counter() - t
    dev = read("dev")
    policy = Policy(arm, s, heads)
    i, j = select(dev, policy)
    idx = (np.arange(len(i)), i, j)
    status = dev["status"][idx]
    info = dict(
        arm=arm,
        seed=s,
        epochs=epochs,
        seconds=elapsed,
        train_worlds=len(a["keys"]),
        dev_success=float((status == 1).mean()),
        dev_risk=float(risk(severity(status, dev["speed"][idx]))),
        dev_shots=float(dev["shots"][idx].mean()),
    )
    obj = dict(
        arm=arm,
        seed=s,
        inputs=signature(split),
        heads=[[h.state_dict() for h in group] for group in heads],
        info=info,
        logs=logs,
    )
    dest = path(arm, s)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp.pt")
    torch.save(obj, tmp)
    tmp.replace(dest)
    verify(arm, s)
    return arm, s, round(info["dev_success"], 4), round(elapsed, 2)


def report():
    rows = []
    traces = []
    for arm in ARMS:
        for s in SEEDS:
            obj = verify(arm, s)
            rows.append(obj["info"])
            traces.extend(dict(arm=arm, seed=s, **r) for r in obj["logs"])
    write("train.csv", rows, ROOT)
    write("learning_trace.csv", traces, ROOT)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arms", nargs="+", choices=ARMS, default=PRIMARY)
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    if args.report:
        report()
        return
    if len(set(args.arms)) != len(args.arms) or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("duplicate training jobs")
    for split in sorted({"dev", *(source(k) for k in args.arms)}):
        pack(split)
    todo = []
    for arm in args.arms:
        for seed in args.seeds:
            if not path(arm, seed).exists():
                todo.append((arm, seed))
            elif not args.resume:
                raise FileExistsError(path(arm, seed))
            else:
                verify(arm, seed)
    if todo:
        with ProcessPoolExecutor(args.workers) as pool:
            for i, info in enumerate(pool.map(fit, todo), 1):
                print(i, len(todo), *info, flush=True)


if __name__ == "__main__":
    main()
