"""New-layout test data. No source re-fitting or irreversible edits to the main study."""

import argparse
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from ...conditional.spec import store
from ...approach.spec import save
from ..spec import SEEDS, fleet
from ..confirm import check as main_check, LOCK as BASE
from ..experiment import collect, METRICS
from ..collect import verify
from ..control import geometry
from ..validation.stable import StablePolicy
from .critic import KINDS, choose, path
from .world import OUT, LOCAL, sha, PANELS, LAGS, N, BLOCK, part, design, simulate

LOCK = OUT / "lock.json"
HERE = Path(__file__).parent
ARMS = ("ignore", "immediate", "ms200", "ms600", "blind", "aware", "schedule", *KINDS)
LEARNING = ("schedule", *KINDS)
FIELDS = ("status", "ticks", "speed", "passed")


def sources():
    files = [HERE / name for name in ("world.py", "study.py", "critic.py")]
    files.extend(
        [
            OUT / "protocol.md",
            OUT / "train.csv",
            BASE,
            HERE.parent / "validation/stable.py",
        ]
    )
    files.extend(path(k, s) for k in KINDS for s in SEEDS)
    return {f.name: sha(f) for f in files}


def check(create=False):
    cfg = main_check()
    info = dict(files=sources(), cfg=cfg)
    if create and not LOCK.exists():
        store(LOCK, info)
    if json.loads(LOCK.read_text()) != info:
        raise ValueError("changed supplemental study")
    return cfg


def action(arm, x, lag, cfg, s=0):
    if arm not in ARMS:
        raise ValueError("invalid arm")
    if arm in ("blind", "aware", "ignore"):
        site, margin = cfg["geometry"]
        return geometry(x, site, margin + (lag / 1000 if arm == "aware" else 0.0))
    if arm == "schedule":
        return StablePolicy(arm, s, cfg).schedule(x)
    if arm in KINDS:
        return choose(x, lag, arm, s)
    return np.full(len(x), {"immediate": 0, "ms200": 1, "ms600": 3}[arm], int)


def shard(p, i):
    return LOCAL / sha(LOCK)[:12] / p / f"{i}.npz"


def table(p):
    return OUT / "tables" / (p + ".npz")


def read(p):
    return verify(table(p), design(p), sha(LOCK))


def worker(job):
    torch.set_num_threads(1)
    p, i = job
    s = part(design(p), slice(i, i + BLOCK))
    f = shard(p, i)
    if not f.exists():
        b, a = collect(s)
        e = fleet(**part(s, a["row"]))
        np.testing.assert_array_equal(e.frame, a["frame"])
        for ms in LAGS[1:]:
            out = simulate(a, e.path, ms)
            for name in FIELDS:
                a[f"{name}_{ms}"] = out[name]
        save(f, tag=sha(LOCK), **s, **a, **{"base_" + k: v for k, v in b.items()})
    verify(f, s, sha(LOCK))
    return job


def combine(p):
    s = design(p)
    pieces = []
    for i in range(0, N, BLOCK):
        b, a = verify(shard(p, i), part(s, slice(i, i + BLOCK)), sha(LOCK))
        a["row"] += i
        pieces.append({**a, **{"base_" + k: v for k, v in b.items()}})
    save(
        table(p),
        **s,
        tag=sha(LOCK),
        **{k: np.concatenate([a[k] for a in pieces]) for k in pieces[0]},
    )
    b, a = read(p)
    print(p, len(b["status"]), len(a["row"]), flush=True)


def selected(b, a, arm, ms, cfg, s):
    j = action(arm, a["x1"], ms, cfg, s)
    k = a["row"]
    r = np.arange(len(k)), j
    v = {name: b[name].copy() for name in METRICS}
    for name in FIELDS:
        y = (
            a[name][r][:, 0]
            if arm == "ignore"
            else (a[name][r][:, 2] if ms == 0 else a[f"{name}_{ms}"][r])
        )
        v[name][k] = y
    v["shots"][k] = a["prior_shots"] + (a["at"][r] >= 0)
    v["delivered"][k] = a["prior_delivered"] + (a["received"][r] >= 0)
    v["work"][k] = a["prior_work"] + a["work"][r]
    return v, j


def main(workers):
    check(create=True)
    todo = []
    for p in PANELS:
        if table(p).exists():
            read(p)
        else:
            todo.extend((p, i) for i in range(0, N, BLOCK))
    if todo:
        with ProcessPoolExecutor(workers) as pool:
            for p, i in pool.map(worker, todo):
                if i + BLOCK >= N:
                    combine(p)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=5)
    main(p.parse_args().workers)
