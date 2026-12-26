"""Causal common-prefix forks for comparing one intervention at different distances."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import numpy as np
import torch
from ..dynamic.inputs import H
from ..dynamic.options import delivered
from ..dynamic.repeat_world import FACTORIAL
from ..dynamic.evaluation_world import REGIMES
from ..risk.world import world, sample, SOURCE
from ..risk.rollout import correction, metrics
from ..risk.fork import Batch
from .spec import OUT, SEEDS, DISTANCES, ids, path
from .features import ready, brake, vector, models


def prepare(items, m, s, engine):
    return Batch(world(items, m, engine), correction(SOURCE), models()[0], SOURCE, s)


def observe(b):
    o = b.ep.observe()
    b.motion.memory.observe(o, delivered(b.e))
    d = b.agent.decide(o, b.ep.slots(o))
    return o, d


def capture(b, distances):
    """Take each lane before the first eligible control step, preserving recurrent state."""
    n = b.e.n
    saved = []
    for _ in distances:
        child = b.take(np.arange(n))
        child.agent.hidden = torch.zeros(1, n, H)
        saved.append(child)
    ticks = np.full((len(distances), n), -1, int)
    while (b.e.status == 0).any():
        raw = b.e.observe()
        for j, distance in enumerate(distances):
            k = np.flatnonzero((ticks[j] < 0) & ready(raw, distance))
            if len(k):
                saved[j].copy_lanes(b, k)
                ticks[j, k] = b.e.ticks[k]
        o, d = observe(b)
        b.e.step(d.cmd, d.slots)
    base = metrics(b.e)
    return base, saved, ticks


def forks(b, distances):
    n = b.e.n
    base, saved, ticks = capture(b, distances)
    states = []
    results = []
    for j, child in enumerate(saved):
        a = ticks[j] >= 0
        e = child.e
        child.copy_lanes(b, np.flatnonzero(~a))
        np.testing.assert_array_equal(e.status == 0, a)
        np.testing.assert_array_equal(e.ticks[a], ticks[j, a])
        o, d = observe(child)
        np.testing.assert_array_equal(ready(o, distances[j]), a)
        plane = o.xyz[:, 0] + o.dist
        state = vector(o, child.motion.memory, np.arange(n), d.cmd)
        state[~a] = 0.0
        states.append(state)
        while (e.status == 0).any():
            live = o.active & a & (plane - o.xyz[:, 0] > -0.62)
            e.step(brake(d.cmd, live), d.slots)
            if (e.status == 0).any():
                o, d = observe(child)
        slow = metrics(e)
        np.testing.assert_array_equal(base[~a], slow[~a])
        results.append(slow)
    return dict(base=base, tick=ticks, state=np.stack(states), slow=np.stack(results))


def jobs(split):
    return product([split], SEEDS, REGIMES, FACTORIAL)


def worker(job):
    (split, s, g, m), distances, engine = job
    torch.set_num_threads(1)
    index = ids(split, s)
    parts = []
    for block in np.array_split(index, max(1, (len(index) + 159) // 160)):
        items = sample(block, g)
        batch = prepare(items, m, s, engine)
        if split == "shift":
            # Unseen stream, slightly longer, temporally correlated service.
            batch.e.stream[:] = 13
            batch.e.service[:] = np.minimum(batch.e.service + 9, 60)
        parts.append(forks(batch, distances))
    data = {
        k: np.concatenate([v[k] for v in parts], axis=0 if k == "base" else 1)
        for k in parts[0]
    }
    dest = path(split, s, g, m)
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, layouts=index, distances=distances, **data)
    tmp.replace(dest)
    return len(index)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "split", choices=["smoke", "train", "cal", "dev", "test", "shift"]
    )
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    (OUT / args.split).mkdir(exist_ok=True, parents=True)
    distances = DISTANCES
    if args.split in ("test", "shift"):
        with np.load(OUT / "locked.npz") as f:
            distances = (float(f["distance"]),)
    todo = [
        (j, distances, "native")
        for j in jobs(args.split)
        if not args.resume or not path(*j).exists()
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        count = 0
        for i, n in enumerate(pool.map(worker, todo), 1):
            count += n
            if i == 1 or i % 5 == 0 or i == len(todo):
                print(args.split, i, len(todo), count, flush=True)


if __name__ == "__main__":
    main()
