"""Shared approach, six complete physical continuations and clock checks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import numpy as np
import torch
from .adjust import combine
from .collect import capture, prepare, observe, jobs
from .data import check, FACTORIAL, REGIMES
from .spec import OUT, ids, path, DISTANCES, SEEDS
from .features import vector, ready
from ..dynamic.scene import HZ
from ..risk.world import sample
from ..risk.rollout import metrics

ANCHOR = 0.90
# Axes: nominal vs brake. Each has no change, down, up.
SIGNS = np.array([0, -1, 1])


def filepath(split, s, g, m):
    return OUT / ("branches_" + split) / f"{s}_{g}_{m}.npz"


def continuations(child, ticks, slow, sign):
    e = child.e
    n = e.n
    use = np.full(n, slow, bool)
    action = np.full(n, sign, int)
    initial = ticks >= 0
    np.testing.assert_array_equal(e.status == 0, initial)
    o, d = observe(child)
    np.testing.assert_array_equal(ready(o, ANCHOR), initial)
    plane = o.xyz[:, 0] + o.dist
    x = vector(o, child.motion.memory, np.arange(n), d.cmd)
    x[~initial] = 0
    while (e.status == 0).any():
        live = o.active & initial & (plane - o.xyz[:, 0] > -0.62)
        v = combine(d.cmd, live, use, action, (e.ticks - ticks) / HZ)
        e.step(v, d.slots)
        if (e.status == 0).any():
            o, d = observe(child)
    return x, metrics(e)


def branches(batch):
    base, states, t = capture(batch, [ANCHOR])
    start = states[0]
    active = t[0] >= 0
    start.copy_lanes(batch, np.flatnonzero(~active))
    n = batch.e.n
    result = np.empty((n, 2, 3, base.shape[1]))
    result[:, 0, 0] = base
    x = None
    for i, j in product(range(2), range(3)):
        if (i, j) == (0, 0):
            continue
        before, out = continuations(start.take(np.arange(n)), t[0], i, SIGNS[j])
        if x is None:
            x = before
        np.testing.assert_array_equal(x, before)
        np.testing.assert_array_equal(base[~active], out[~active])
        result[:, i, j] = out
    return dict(tick=t[0], state=x, metrics=result)


def world(split, s, g, m, block):
    b = prepare(sample(block, g), m, s, "native")
    if split in ("transfer", "delay"):
        b.e.stream[:] = 13
        b.e.service[:] = np.minimum(b.e.service + 9, 60)
    return b


def blocks(index):
    return np.array_split(index, max(1, (len(index) + 159) // 160))


def worker(job):
    torch.set_num_threads(1)
    split, s, g, m = job
    index = ids(split, s)
    pieces = [branches(world(*job, block)) for block in blocks(index)]
    data = {k: np.concatenate([x[k] for x in pieces]) for k in pieces[0]}
    if split in ("train", "cal", "dev"):
        with np.load(path(*job)) as f:
            j = DISTANCES.index(ANCHOR)
            np.testing.assert_array_equal(f["layouts"], index)
            np.testing.assert_array_equal(f["tick"][j], data["tick"])
            np.testing.assert_allclose(f["state"][j], data["state"], atol=2e-6)
            np.testing.assert_array_equal(f["base"], data["metrics"][:, 0, 0])
            np.testing.assert_array_equal(f["slow"][j], data["metrics"][:, 1, 0])
        data = {"changes": data["metrics"][:, :, 1:]}
    dst = filepath(*job)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, layouts=index, **data)
    tmp.replace(dst)


def load(split):
    shape = (len(SEEDS), len(ids(split, 0)), len(FACTORIAL), len(REGIMES))
    x = np.empty((*shape, 139), np.float32)
    t = np.empty(shape, int)
    endpoints = np.empty((*shape, 2, 3, 13))
    for s, i, j in product(SEEDS, range(len(FACTORIAL)), range(len(REGIMES))):
        ix = (s, slice(None), i, j)
        key = (split, s, REGIMES[j], FACTORIAL[i])
        with np.load(filepath(*key)) as f:
            np.testing.assert_array_equal(f["layouts"], ids(split, s))
            if "changes" in f:
                with np.load(path(*key)) as original:
                    np.testing.assert_array_equal(original["layouts"], f["layouts"])
                    k = DISTANCES.index(ANCHOR)
                    x[ix] = original["state"][k]
                    t[ix] = original["tick"][k]
                    a = endpoints[ix]
                    a[:, 0, 0] = original["base"]
                    a[:, 1, 0] = original["slow"][k]
                    a[:, :, 1:] = f["changes"]
            else:
                x[ix] = f["state"]
                t[ix] = f["tick"]
                endpoints[ix] = f["metrics"]
    check(endpoints)
    assert np.isfinite(x).all()
    assert ((x[..., 22] * 6 <= ANCHOR + 1e-5) | (t < 0)).all()
    assert (np.ptp(endpoints[t < 0], axis=(1, 2)) == 0).all()
    return x, t, endpoints


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "split", choices=["smoke", "train", "cal", "dev", "vertical", "transfer"]
    )
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.split in ("vertical", "transfer") and not (OUT / "adjustment.npz").exists():
        raise RuntimeError("select on development first")
    jobs_to_run = [
        j for j in jobs(args.split) if not args.resume or not filepath(*j).exists()
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        for i, _ in enumerate(pool.map(worker, jobs_to_run), 1):
            if i == 1 or i % 10 == 0 or i == len(jobs_to_run):
                print(args.split, i, len(jobs_to_run), flush=True)
