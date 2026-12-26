"""Restartable two-stage acquisition. Holdout flights require a frozen controller lock."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
import torch
from ..approach.spec import save
from ..conditional.spec import store
from ..timing.experiment import METRICS
from ..adaptive.queue.evaluate import freeze as parent, LOCK as BASE
from .world import ROOT, LOCAL, HERE, sha, part, design, BLOCK
from .tree import collect, validate

LOCK = ROOT / "world.json"
POLICY = ROOT / "lock.json"
PUBLIC = ("probe", "valid", "train")


def sources():
    files = [BASE, ROOT / "protocol.md", HERE / "feedback.cpp", HERE / "CMakeLists.txt"]
    files.extend(HERE / (name + ".py") for name in ("world", "tree", "physics", "data"))
    files.extend(
        HERE.parent / name
        for name in (
            "timing/continuation.cpp",
            "dynamic/dynamics.cpp",
            "dynamic/evaluation_world.py",
            "dynamic/reflection.py",
            "dynamic/perturb.py",
            "joint/world.py",
            "decision/world.py",
            "window/world.py",
            "window/disturbance.py",
            "replan/spec.py",
        )
    )
    return {
        str(p.relative_to(ROOT.parent)).replace(chr(92), "/"): sha(p) for p in files
    }


def check(create=False):
    parent()
    info = sources()
    if create and not LOCK.exists():
        store(LOCK, info)
    if json.loads(LOCK.read_text(encoding="utf8")) != info:
        raise ValueError("altered flight design")


@lru_cache(maxsize=6)
def tag(split):
    return sha(LOCK) if split in PUBLIC else sha(POLICY)


def file(split):
    return ROOT / "tables" / (split + ".npz")


def shard(split, i):
    return LOCAL / tag(split)[:16] / split / f"{i}.npz"


def get(f, split, s):
    with np.load(f, allow_pickle=False) as d:
        if d["tag"].item() != tag(split):
            raise ValueError("unmatched lock")
        for k, v in s.items():
            np.testing.assert_array_equal(d[k], v)
        b = {k: d["base_" + k] for k in METRICS}
        a = {
            k: d[k]
            for k in d.files
            if k not in s and not k.startswith("base_") and k != "tag"
        }
    return validate(b, a, s)


def read(split):
    return get(file(split), split, design(split))


def worker(job):
    torch.set_num_threads(1)
    split, i = job
    s = part(design(split), slice(i, i + BLOCK))
    f = shard(split, i)
    if not f.exists():
        b, a = collect(s)
        validate(b, a, s)
        save(f, tag=tag(split), **s, **a, **{"base_" + k: v for k, v in b.items()})
    get(f, split, s)
    return job


def combine(split):
    s = design(split)
    parts = []
    for i in range(0, len(s["keys"]), BLOCK):
        b, a = get(shard(split, i), split, part(s, slice(i, i + BLOCK)))
        a["row"] += i
        parts.append({**a, **{"base_" + k: v for k, v in b.items()}})
    save(
        file(split),
        tag=tag(split),
        **s,
        **{k: np.concatenate([v[k] for v in parts]) for k in parts[0]},
    )
    b, a = read(split)
    print(split, len(b["status"]), len(a["row"]), "validated", flush=True)


def acquire(splits, workers):
    check(create=True)
    if any(p not in PUBLIC for p in splits):
        from .freeze import freeze

        freeze()
    todo = []
    for split in splits:
        if file(split).exists():
            read(split)
        else:
            todo.extend((split, i) for i in range(0, len(design(split)["keys"]), BLOCK))
    if todo:
        with ProcessPoolExecutor(workers) as pool:
            for split, i in pool.map(worker, todo):
                if (i // BLOCK + 1) % 5 == 0:
                    print(split, i + BLOCK, flush=True)
                if i + BLOCK == len(design(split)["keys"]):
                    combine(split)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "splits", nargs="*", default=list(PUBLIC), choices=(*PUBLIC, "test", "six")
    )
    p.add_argument("--workers", type=int, default=4)
    options = p.parse_args()
    acquire(options.splits, options.workers)
