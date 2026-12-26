"""Freeze development choices, collect independent trajectories and score closed-loop policies."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from ..conditional.spec import store
from ..conditional.cost import severity, risk
from ..conditional.metrics import Paired
from ..approach.spec import save
from ..replan.freeze import check as parent
from .spec import ROOT, HERE, LAB, SEEDS, PANELS, LIMITS, N, GAINS, sha
from .control import geometry
from .collect import read, acquire, stamp, scene, build_paths, file
from .policy import LEARNED, METHODS, FIXED, path, Policy, choose
from .learn import score
from .train import verify

LOCK = ROOT / "lock.json"
KEYS = (
    "success",
    "risk",
    "shots",
    "busy_s",
    "timeout",
    "collision",
    "first",
    "second",
    "boundary",
    "severity",
    "cvar",
)


def config():
    _, a = read("valid")
    z = score(a)
    geom = []
    for d in (1.5, 1.8, 2.1, 2.4, 2.7, 3.0, 3.3):
        for margin in (0.2, 0.3, 0.35, 0.45, 0.55, 0.7):
            j = geometry(a["x1"], d, margin)
            geom.append((float(z[np.arange(len(j)), j, 2].mean()), d, margin))
    i, g = np.unravel_index(z.mean(0).argmax(), (6, 5))
    return dict(
        geometry=list(max(geom)[1:]),
        fixed=int(z.mean(0)[:, 2].argmax()),
        pair=[int(i), float(GAINS[g])],
    )


def sources():
    fs = [path(m, s) for m in LEARNED for s in SEEDS] + [
        file("train"),
        file("valid"),
        ROOT / "selection.md",
        *list(HERE.glob("*.py")),
    ]
    return {
        f.relative_to(LAB).as_posix(): sha(f)
        for f in fs
        if f.name not in ("audit.py", "report.py", "page.py")
    }


def check():
    parent()
    for m in LEARNED:
        for s in SEEDS:
            verify(m, s)
    d = dict(cfg=config(), tag=stamp(), files=sources())
    if not LOCK.exists():
        store(LOCK, d)
    if json.loads(LOCK.read_text()) != d:
        raise ValueError("freeze mismatch")
    return d["cfg"]


def full(b, a, sim, j, g):
    r = np.arange(len(j))
    y = sim.simulate(r, j, g)
    v = {k: t.copy() for k, t in b.items()}
    idx = a["row"]
    for k, i in (("status", 0), ("ticks", 1), ("speed", 2), ("passed", 7)):
        v[k][idx] = y[:, i]
    v["shots"][idx] = a["prior_shots"] + (a["at"][r, j] >= 0)
    v["work"][idx] = a["prior_work"] + a["work"][r, j]
    v["delivered"][idx] = a["prior_delivered"] + (a["received"][r, j] >= 0)
    return v


def metrics(v, paired):
    st = v["status"]
    cost = severity(st, v["speed"])
    data = [
        st == 1,
        None,
        v["shots"],
        v["work"] / 200,
        st == 4,
        st == 2,
        (st == 2) & (v["passed"] == 0),
        (st == 2) & (v["passed"] == 1),
        st == 3,
        cost,
    ]
    table = np.array([x.mean() if x is not None else risk(cost) for x in data])
    draws = np.stack(
        [paired.mean(x[..., None]) if x is not None else np.zeros(10000) for x in data]
    )
    tail = paired.tail(cost[..., None])
    draws[1] = 0.75 * draws[-1] + 0.25 * tail
    return np.r_[table, (table[1] - 0.75 * table[-1]) * 4], np.vstack((draws, tail))


def worker(job):
    torch.set_num_threads(1)
    p, h = job
    cfg = json.loads(LOCK.read_text())["cfg"]
    b, a = read(job, sha(LOCK))
    sim = scene(a, build_paths(job, a))
    z = Paired((5, N, 1))
    one = Paired((1, N, 1))
    one.ld = z.ld
    one.layouts = z.layouts
    rows = []
    decisions = []
    for m in METHODS:
        trials = []
        plans = []
        for s in (0,) if m in FIXED else SEEDS:
            if m == "parent":
                v = b
                plans.append(np.full((2, sim.n), -1.0))
            else:
                j, g = choose(a, Policy(m, s, cfg))
                v = full(b, a, sim, j, g)
                plans.append(np.stack([j, g]))
            trials.append(v)
        decisions.append(np.broadcast_to(np.stack(plans), (5, 2, sim.n)))
        v = {k: np.stack([t[k] for t in trials]) for k in b}
        rows.append(metrics(v, one if m in FIXED else z))
    save(
        ROOT / "choices" / f"{p}_{h}.npz",
        methods=np.array(METHODS),
        decision=np.stack(decisions),
        table=sha(file(job)),
    )
    from .spec import RUN

    save(
        RUN / "results" / f"{p}_{h}.npz",
        points=np.stack([r[0] for r in rows]),
        draws=np.stack([r[1] for r in rows]),
        lock=sha(LOCK),
    )
    return job


def main(workers):
    check()
    jobs = [(p, h) for h in LIMITS for p in PANELS]
    acquire(jobs, workers, sha(LOCK))
    with ProcessPoolExecutor(workers) as pool:
        for i, key in enumerate(pool.map(worker, jobs)):
            print("scored", i + 1, key, flush=True)
    from .report import report

    report()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=5)
    main(p.parse_args().workers)
