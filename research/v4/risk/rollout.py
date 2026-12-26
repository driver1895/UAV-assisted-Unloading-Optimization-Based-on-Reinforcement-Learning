"""Same-conditions CPU rollouts for matched motion options, plus the P controls."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from functools import lru_cache
from itertools import product
import numpy as np
import torch

from ..dynamic.height import Correction
from ..dynamic.options import delivered
from ..dynamic.target_eval import make
from ..dynamic.target_world import Episode
from ..dynamic.evaluation_world import REGIMES
from ..dynamic.repeat_world import FACTORIAL
from .belief import load_predictor
from .motion import Approach, Fixed, NAMES, K
from .world import ROOT, SOURCE, SEEDS, world, sample, layouts

METRICS = (
    "success",
    "unsafe",
    "cost",
    "busy",
    "shots",
    "elapsed",
    "unsafe_speed",
    "fast_contact",
    "loss",
    "delivered",
    "steps",
    "timeout",
    "passed",
)
PILOT = {"pilot": (48001, 80), "screen": (48201, 40), "check": (48401, 64)}
BASE = (*NAMES, "P_M", "P_J")
OPTIONS = list(product(range(K), repeat=2))


def ids(split, s):
    if split in PILOT:
        start, n = PILOT[split]
        a = np.arange(start, start + n)
    else:
        a = layouts(split)
    return a[s::5] if split in ("pilot", "value", "screen") else a


def metrics(e):
    passed = e.status == 1
    unsafe = (e.status == 2) | (e.status == 3)
    elapsed = e.ticks / 200
    cost = np.where(passed, elapsed, 15)
    speed = np.linalg.norm(e.pose[:, 3:6], axis=1)
    loss = (
        (~passed).astype(float)
        + 0.5 * unsafe * np.minimum(1.0, speed / 3) ** 2
        + 0.1 * cost / 15
    )
    assert np.all(e.status > 0) and np.all(e.spent <= 8)
    assert np.all(e.completed <= e.spent) and np.all(e.work <= e.ticks)
    return np.column_stack(
        (
            passed,
            unsafe,
            cost,
            e.work / 200,
            e.spent,
            elapsed,
            unsafe * speed,
            unsafe & (speed >= 2.3),
            loss,
            e.completed,
            e.steps,
            e.status == 4,
            e.passed,
        )
    )


@lru_cache(maxsize=4)
def correction(source):
    return Correction(source / "height.npz")


def run(
    root, source, engine, items, s, m, choices, kind="M", frontend="support", grid=None
):
    e = world(items, m, engine, frontend) if grid is None else grid
    ep = Episode(e, correction(source), kind == "M")
    net = make(source, s, kind)
    controller = (
        Approach(e.n, load_predictor(root / "belief.npz"))
        if choices is not None
        else None
    )
    while (e.status == 0).any():
        o = ep.observe()
        slot = ep.slots(o)
        if controller is not None:
            o = controller.observe(o, delivered(e), choices)
        d = net.decide(o, slot)
        cmd = controller.command(d.cmd) if controller is not None else d.cmd
        e.step(cmd, d.slots)
    record = {"metrics": metrics(e)}
    if controller is not None:
        record.update(
            action=controller.action, tick=controller.tick, state=controller.state
        )
    return record


def path(root, split, s, g, m, label="data"):
    return root / split / f"{label}_{s}_{g}_{m}.npz"


def jobs(root, source, engine, split, label):
    # Alternate seed and profile order; every output file is one complete block.
    for m in FACTORIAL:
        for g in REGIMES:
            for s in SEEDS:
                yield root, source, engine, split, s, g, m, label


def worker(job):
    root, source, engine, split, s, g, m, label = job
    torch.set_num_threads(1)
    index = ids(split, s)
    items = sample(index, g)
    grid = world(items, m, engine)
    data = {"layouts": index}
    if split in ("pilot", "value"):
        from .fork import grid_rollouts

        data.update(
            grid_rollouts(
                grid,
                correction(source),
                load_predictor(root / "belief.npz"),
                source,
                s,
                metrics,
            )
        )
        n = len(items) * K * K
    else:
        if label == "base":
            names = BASE
            fleet = grid.take(np.tile(np.arange(len(items)), K))
            choices = Fixed(
                np.repeat(np.arange(K), len(items))[:, None].repeat(2, axis=1)
            )
            out = run(root, source, engine, items, s, m, choices, grid=fleet)
            rows = [out["metrics"]]
            for kind in ("M", "J"):
                rows.append(
                    run(root, source, engine, items, s, m, None, kind, "plane")[
                        "metrics"
                    ]
                )
            data.update(
                metrics=np.concatenate(rows).reshape(len(names), len(items), -1),
                names=np.array(names),
            )
        else:
            from .value import Router, LEARNED

            names = LEARNED
            fleet = grid.take(np.tile(np.arange(len(items)), len(names)))
            out = run(
                root, source, engine, items, s, m, Router(root, len(items)), grid=fleet
            )
            for k, v in out.items():
                data[k] = v.reshape(len(names), len(items), *v.shape[1:])
            data["names"] = np.array(names)
        n = len(names) * len(items)
    dst = path(root, split, s, g, m, label)
    tmp = dst.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(dst)
    return n


def collect(root, source, engine, split, label, workers, resume):
    if split in ("pilot", "value") and label != "data":
        raise ValueError("use data for branch runs")
    if split not in ("pilot", "value") and label == "data":
        raise ValueError("choose base or learned")
    if (
        split in ("check", "test", "shift")
        and not (root / "fixed_selection.csv").exists()
    ):
        raise ValueError("select the fixed policy before testing")
    (root / split).mkdir(exist_ok=True, parents=True)
    todo = [
        j
        for j in jobs(root, source, engine, split, label)
        if not resume or not path(root, *j[3:]).exists()
    ]
    with ProcessPoolExecutor(workers) as pool:
        count = 0
        for i, n in enumerate(pool.map(worker, todo), 1):
            count += n
            if i == 1 or i % 5 == 0 or i == len(todo):
                print(split, label, i, "/", len(todo), count, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--engine", default="auto", choices=("auto", "native", "python"))
    p.add_argument("--workers", type=int, default=5)
    p.add_argument(
        "--split", choices=(*PILOT, "value", "dev", "test", "shift"), required=True
    )
    p.add_argument("--label", choices=("data", "base", "learned"), default="data")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    collect(a.out, a.source, a.engine, a.split, a.label, a.workers, a.resume)
