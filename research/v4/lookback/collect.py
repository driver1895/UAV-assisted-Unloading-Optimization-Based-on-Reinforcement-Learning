"""Reconstruct development histories and test hidden-service ambiguity on validation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from ..approach.spec import save
from ..timing.experiment import METRICS
from ..twostep.data import read
from ..twostep.world import BLOCK, LAB, part, design, sha
from ..uplift.develop import ROOT as J, verify, geometric_continuations
from .branches import FUTURES, prefix, follow

ROOT = LAB / "research/results49k"
HERE = Path(__file__).resolve().parent
LOCAL = LAB / "runs/49k"
SPLITS = ("valid", "train")


def tag():
    files = (
        J / "lock.json",
        ROOT / "diagnostics.md",
        HERE / "records.py",
        HERE / "branches.py",
        HERE / "collect.py",
    )
    return "-".join(sha(p)[:12] for p in files)


def worker(job):
    torch.set_num_threads(1)
    split, i, cfg, folder = job
    path = folder / f"{split}_{i}.npz"
    if not path.exists():
        s = part(design(split), slice(i, i + BLOCK))
        _, roots, snap = prefix(s)
        roots["row"] += i
        if split == "valid":
            outcome = follow(snap, cfg, vary_service=True)
            roots.update({k: outcome[k] for k in METRICS})
        save(path, **roots)
    return path


def combine(split, cfg, files):
    parts = []
    for path in files:
        with np.load(path, allow_pickle=False) as d:
            parts.append(dict(d))
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    _, tree = read(split)
    for key in ("row", "t1", "x1"):
        np.testing.assert_array_equal(data[key], tree[key])
    result = dict(row=tree["row"], history=data["history"], source=tag())
    if split == "valid":
        selected = design(split)["plan"][tree["row"], -2:]
        same = (selected[:, None] == FUTURES).all(2)
        np.testing.assert_array_equal(same.sum(1), 1)
        for key, value in geometric_continuations(tree, cfg).items():
            np.testing.assert_allclose(
                data[key][same], value, atol=1e-9 if key == "speed" else 0, rtol=0
            )
        result["status"] = data["status"].astype("i1")
    save(ROOT / f"{split}.npz", **result)
    print(split, len(data["row"]), "first decisions verified", flush=True)


def read_history(split):
    if split not in SPLITS:
        raise ValueError("only development layouts")
    with np.load(ROOT / f"{split}.npz", allow_pickle=False) as data:
        if data["source"].item() != tag():
            raise ValueError("changed history collector")
        return dict(data)


def main(workers):
    cfg = verify(J)["cfg"]
    folder = LOCAL / tag()
    with ProcessPoolExecutor(workers) as pool:
        jobs = {}
        for split in SPLITS:
            if (ROOT / f"{split}.npz").exists():
                read_history(split)
                continue
            jobs[split] = [
                pool.submit(worker, (split, i, cfg, folder))
                for i in range(0, len(design(split)["keys"]), BLOCK)
            ]
        for split, tasks in jobs.items():
            files = []
            for i, task in enumerate(tasks, 1):
                files.append(task.result())
                if i % 4 == 0:
                    print(split, i, "/", len(tasks), flush=True)
            combine(split, cfg, files)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    main(p.parse_args().workers)
