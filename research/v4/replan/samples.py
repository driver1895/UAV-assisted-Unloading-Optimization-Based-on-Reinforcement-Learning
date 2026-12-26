"""Freeze public tracks on a common reference policy. Replies contain targets for training only."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
import torch
from ..dynamic.scene import GOAL, HZ
from ..approach.spec import save
from ..decision.deploy import Team
from ..decision.options import Controller
from ..decision.freeze import check
from .spec import ROOT, RUN, cohort, fleet, part, provenance, sha

STEPS = np.arange(13) * int(0.2 * HZ)


@lru_cache(maxsize=1)
def team():
    return Team()


def examples(e, keys, teacher):
    ctrl = Controller(e.n, teacher)
    rows = []
    while (e.status == 0).any():
        o = e.observe()
        cmd, slots = ctrl.step(o)
        k = np.flatnonzero(o.fresh & o.known & o.active)
        if len(k):
            # Truth is consulted strictly after the action. It never updates the tracker.
            d = np.abs(e.frame[k, :, 0] - (o.xyz[k, 0] + o.dist[k])[:, None])
            valid = (d.min(1) < 0.4) & (e.ticks[k] + STEPS[-1] < e.path.shape[1])
            g = d.argmin(1)[valid]
            k = k[valid]
            if len(k):
                t = e.ticks[k, None] + STEPS
                y = (e.path[k[:, None], t, g[:, None]] - GOAL[1:]).astype("f")
                rows.append(
                    dict(
                        keys=keys[k],
                        x=ctrl.forecast.track.features(o, k),
                        y=y,
                        ticks=e.ticks[k],
                        eta=o.eta[k].astype("f"),
                        gate=g.astype("i1"),
                        budget=o.budget[k],
                        eligible=o.eligible[k],
                    )
                )
        e.step(cmd, slots)
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


@lru_cache(maxsize=1)
def tag():
    msg = json.dumps(dict(base=provenance(), samples=sha(__file__)), sort_keys=True)
    return hashlib.sha256(msg.encode()).hexdigest()


def read(path, s):
    with np.load(path, allow_pickle=False) as r:
        if r["tag"].item() != tag() or not np.array_equal(r["ids"], s["keys"]):
            raise ValueError("stale observations")
        a = {k: r[k] for k in r.files if k not in ("ids", "tag")}
    if (
        not np.isin(a["keys"], s["keys"]).all()
        or not np.isfinite(a["x"]).all()
        or not np.isfinite(a["y"]).all()
        or a["x"].shape != (len(a["keys"]), 42)
        or a["y"].shape != (len(a["keys"]), 13, 2)
    ):
        raise ValueError("invalid samples")
    return a


def worker(job):
    torch.set_num_threads(1)
    split, i = job
    s = part(cohort(split), slice(i, i + 320))
    path = RUN / "samples" / f"{split}_{i}.npz"
    if not path.exists():
        save(path, ids=s["keys"], tag=tag(), **examples(fleet(**s), s["keys"], team()))
    return path


def file(split):
    return ROOT / "tracks" / (split + ".npz")


def collect(split, workers):
    check()
    s = cohort(split)
    jobs = [(split, i) for i in range(0, len(s["keys"]), 320)]
    with ProcessPoolExecutor(workers) as pool:
        blocks = []
        for j, ((_, i), p) in enumerate(zip(jobs, pool.map(worker, jobs))):
            blocks.append(read(p, part(s, slice(i, i + 320))))
            if j % 5 == 0:
                print(split, j + 1, len(jobs), flush=True)
    a = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    save(file(split), ids=s["keys"], tag=tag(), **a)
    print(split, len(a["keys"]), len(np.unique(a["keys"])), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    for name in ("dev", "fit"):
        collect(name, args.workers)
