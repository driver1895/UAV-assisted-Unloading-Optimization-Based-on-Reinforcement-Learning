"""Deployment on fresh layouts. Timelines are never inputs to the pilot."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from ..braking.safety import terminal
from ..approach.spec import save
from .deploy import Pilot, Team
from .spec import ROOT, RUN, SEEDS, SOURCE, sha, BUDGETS
from .policy import path
from .world import world, PANELS
from .train import verify

OUT = ROOT / "risk"
SIZES = {"fit": (684097, 12288), "dev": (680001, 4096), "test": (750001, 20480)}
SESSION = 1024
SIZE = 256


def session(split, i):
    first, n = SIZES[split]
    if i < 0 or i >= n // SESSION:
        raise ValueError("bad session number")
    keys = first + i * SESSION + np.arange(SESSION)
    rng = np.random.default_rng([49142, first, i])
    base = PANELS if split == "test" else SOURCE
    order = rng.permutation(base)
    if split == "fit":
        panels = np.tile(order, SESSION // len(order))
        rng.shuffle(panels)
    else:
        half = len(base) // 2
        change = rng.integers(0, 5, half) * 8 + rng.integers(0, 8, half)
        lengths = rng.permutation(SESSION // len(base) + np.r_[change, -change])
        panels = np.repeat(order, lengths)
    z = rng.permutation(SESSION) % 16
    return dict(keys=keys, panels=panels, codes=z % 4, budget=np.array(BUDGETS)[z // 4])


def block(split, i):
    return {
        k: v[(i % 4) * SIZE : (i % 4 + 1) * SIZE]
        for k, v in session(split, i // 4).items()
    }


def shard(split, i):
    return RUN / "stream" / split / f"{i}.npz"


@lru_cache(maxsize=1)
def signature():
    files = [path("joint", s) for s in SEEDS]
    files.extend(
        Path(__file__).with_name(k + ".py")
        for k in (
            "deploy",
            "stream",
            "policy",
            "preview",
            "world",
            "frontend",
            "options",
            "tree",
            "spec",
        )
    )
    return json.dumps({p.name: sha(p) for p in files}, sort_keys=True)


@lru_cache(maxsize=1)
def team():
    return Team()


def fly(e):
    p = Pilot(e.n, team())
    while (e.status == 0).any():
        e.step(*p.step(e.observe()))
    return dict(
        **terminal(e),
        x=p.ctrl.x,
        when=p.ctrl.when,
        action=p.ctrl.action,
        raw=p.risk,
        spread=p.spread,
        gap=p.gap,
    )


def worker(job):
    torch.set_num_threads(1)
    s = block(*job)
    a = fly(world(**s))
    save(shard(*job), **a, **s, source=signature())
    return job


def checked(f, s):
    with np.load(f, allow_pickle=False) as data:
        if str(data["source"]) != signature():
            raise ValueError("changed deployment")
        a = {k: data[k] for k in data.files if k != "source"}
    for k, v in s.items():
        np.testing.assert_array_equal(a[k], v)
    if (
        (a["shots"] > a["budget"]).any()
        or (a["work"] > a["ticks"]).any()
        or not np.isin(a["status"], (1, 2, 3, 4)).all()
    ):
        raise ValueError("invalid outcomes")
    np.testing.assert_array_equal(a["when"] >= 0, a["action"] >= 0)
    return a


def read(split):
    sessions = [session(split, i) for i in range(SIZES[split][1] // SESSION)]
    data = checked(
        OUT / (split + ".npz"),
        {k: np.stack([s[k] for s in sessions]) for k in sessions[0]},
    )
    return data


def collect(split, workers, resume):
    if split == "test":
        from .calibrate import verify_calibration

        verify_calibration()
    for seed in SEEDS:
        verify("joint", seed)
    n = SIZES[split][1] // SIZE
    jobs = []
    for i in range(n):
        if not shard(split, i).exists():
            jobs.append((split, i))
        elif not resume:
            raise FileExistsError(shard(split, i))
        else:
            checked(shard(split, i), block(split, i))
    if jobs:
        with ProcessPoolExecutor(workers) as pool:
            for j, v in enumerate(pool.map(worker, jobs), 1):
                if j % 8 == 0 or j == len(jobs):
                    print(split, j, len(jobs), flush=True)
    rows = [checked(shard(split, i), block(split, i)) for i in range(n)]
    save(
        OUT / (split + ".npz"),
        **{
            k: np.concatenate([r[k] for r in rows]).reshape(
                n // 4, SESSION, *rows[0][k].shape[1:]
            )
            for k in rows[0]
        },
        source=signature(),
    )
    read(split)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("splits", nargs="+", choices=SIZES)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    for split in a.splits:
        collect(split, a.workers, a.resume)
