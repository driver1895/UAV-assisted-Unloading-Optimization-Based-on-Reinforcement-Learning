"""Provenance checks and restartable acquisition. No test outcomes during fitting."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from functools import lru_cache
import numpy as np
import torch
from ..approach.spec import save
from ..replan.freeze import LOCK as PARENT, check as parent
from ..window.score import write
from .spec import ROOT, RUN, HERE, sha, assignment, part, BLOCK, fleet, design
from .experiment import collect, METRICS
from .control import trim, deadline
from .kernel import Scene


@lru_cache(maxsize=1)
def stamp():
    files = [
        PARENT,
        ROOT / "protocol.md",
        *[
            HERE / k
            for k in (
                "spec.py",
                "experiment.py",
                "control.py",
                "kernel.py",
                "collect.py",
                "continuation.cpp",
                "CMakeLists.txt",
            )
        ],
    ]
    return hashlib.sha256("".join(sha(f) for f in files).encode()).hexdigest()


def data(split):
    if isinstance(split, tuple):
        return design(*split)
    return assignment(split)


def name(split):
    return "_".join(split) if isinstance(split, tuple) else split


def file(split):
    return ROOT / "tables" / (name(split) + ".npz")


def shard(split, i):
    return RUN / "shards" / stamp()[:12] / name(split) / f"{i}.npz"


def verify(path, s, tag):
    with np.load(path, allow_pickle=False) as d:
        if d["tag"].item() != tag:
            raise ValueError("stale trajectory table")
        for k, v in s.items():
            np.testing.assert_array_equal(d[k], v)
        a = {
            k: d[k]
            for k in d.files
            if k not in s and k != "tag" and not k.startswith("base_")
        }
        b = {f: d["base_" + f] for f in METRICS}
    r = a["row"]
    if not len(r) or r[0] < 0 or r[-1] >= len(s["keys"]) or (np.diff(r) <= 0).any():
        raise ValueError("invalid event order")
    if (
        a["status"].shape != (len(r), 6, 5)
        or not np.isin(a["status"], (1, 2, 3, 4)).all()
    ):
        raise ValueError("invalid outcomes")
    live = a["post"][:, :, 0] >= 0
    for k in ("speed", "status", "passed", "ticks"):
        v = a[k]
        if not np.all(v[~live] == v[~live][:, :1]) or not np.all(
            v[:, :, 0] == v[:, :1, 0]
        ):
            raise ValueError("an unseen packet changed an action")
    if (a["start"] % 20).any() or not np.all(a["x1"][:, 2] == 1):
        raise ValueError("illegal decision")
    if not (a["post"][:, :, 0][live] == a["received"][live]).all():
        raise ValueError("noncausal posterior")
    if ((a["received"] >= 0) & (a["at"] < 0)).any() or (
        a["prior_shots"] >= s["budget"][r]
    ).any():
        raise ValueError("invalid exposure ledger")
    if not all(np.isfinite(v).all() for v in a.values()):
        raise ValueError("nonfinite")
    return b, a


def read(split, tag=None):
    return verify(file(split), data(split), tag or stamp())


def worker(job):
    torch.set_num_threads(1)
    split, i, tag = job
    block = part(data(split), slice(i, i + BLOCK))
    f = shard(split, i)
    if not f.exists():
        b, a = collect(block)
        save(f, tag=tag, **block, **{"base_" + k: v for k, v in b.items()}, **a)
    verify(f, block, tag)
    return split, i


def combine(split, tag):
    s = data(split)
    tables = []
    for i in range(0, len(s["keys"]), BLOCK):
        b, a = verify(shard(split, i), part(s, slice(i, i + BLOCK)), tag)
        a["row"] += i
        tables.append({**{"base_" + k: v for k, v in b.items()}, **a})
    save(
        file(split),
        tag=tag,
        **s,
        **{k: np.concatenate([a[k] for a in tables]) for k in tables[0]},
    )
    b, a = read(split, tag)
    print(split, len(b["status"]), len(a["row"]), flush=True)


def npz_matches(path, tag):
    with np.load(path, allow_pickle=False) as d:
        return d["tag"].item() == tag


def acquire(splits, workers, tag):
    todo = []
    for split in splits:
        if file(split).exists() and npz_matches(file(split), tag):
            read(split, tag)
        else:
            todo.extend(
                (split, i, tag) for i in range(0, len(data(split)["keys"]), BLOCK)
            )
    if todo:
        with ProcessPoolExecutor(workers) as pool:
            for j, (split, i) in enumerate(pool.map(worker, todo), 1):
                if j % 12 == 0:
                    print("completed", j, len(todo), flush=True)
                if i + BLOCK >= len(data(split)["keys"]):
                    combine(split, tag)


def build_paths(split, a):
    # Regenerate the exogenous motion field instead of archiving gigabytes of duplicate paths.
    s = data(split)
    k = a["row"]
    values = None
    for i in range(0, len(k), BLOCK):
        rows = k[i : i + BLOCK]
        e = fleet(**part(s, rows))
        np.testing.assert_array_equal(e.frame, a["frame"][i : i + BLOCK])
        if values is None:
            values = np.empty((len(k), *e.path.shape[1:]))
        values[i : i + BLOCK] = e.path
    return values


def scene(a, paths):
    return Scene(a["pose"], a["start"], a["prior"], a["post"], a["frame"], paths)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    parent()
    write(
        "response.csv",
        [dict(seconds=t, lateral=y, vertical=z) for t, y, z in trim()],
        ROOT,
    )
    print("deadlines", deadline())
    acquire(["probe", "valid", "train"], args.workers, stamp())
