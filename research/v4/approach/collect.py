"""Full-length counterfactual flight after one first-gate intervention."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
import numpy as np
import torch
from ..dynamic.scene import HZ
from ..dynamic.inputs import H
from ..dynamic.options import delivered
from ..intervention.runtime import Bounded
from ..intervention.features import vector, models
from ..intervention.vertical_data import blocks
from ..intervention.collect import prepare
from ..risk.world import sample
from ..risk.rollout import metrics
from ..risk.safe import strata
from .spec import jobs, ids, dest, first, save, SPLITS
from .runtime import ANCHOR, ARMS, TwoGate, constant


def world(split, s, g, m, index):
    b = prepare(sample(index, g), m, s, "native")
    if split == "shift":
        b.e.service[:] = np.minimum(b.e.service + 9, 60)
        b.e.stream[:] = 13
    return b


def labels(b, o, ctrl, k, gate):
    """Offline only. True center relative to own pose at estimated crossing time.
    Last four columns are lower and upper limits from the previous flight predictor.
    """
    t = np.rint(o.eta[k] * HZ).astype(int) + b.e.ticks[k]
    t = np.minimum(t, b.e.path.shape[1] - 1)
    center = b.e.path[k, t, gate] - o.xyz[k, 1:]
    pred, edges, scale = models()
    x = ctrl.late.memory.encode(o, k, o.eta[k])
    q = pred.predict(x, o.target[k])
    w = scale[1 + strata(x[:, 4:6], edges)]
    lo = q.center + (q.lower - q.center) * w - o.xyz[k, 1:]
    hi = q.center + (q.upper - q.center) * w - o.xyz[k, 1:]
    return np.column_stack((center, lo, hi))


def flight(
    b, policy, save_prefix=None, record=False, scheduler=None, *, nominal_second=False
):
    e = b.e
    late = Bounded(e.n)
    late.memory = b.motion.memory
    ctrl = TwoGate(e.n, policy, late)
    if record:
        y = np.zeros((e.n, 2, 6), np.float32)
        x2 = np.zeros_like(ctrl.x)
    while (e.status == 0).any():
        if save_prefix is not None:
            raw = e.observe()
            k = np.flatnonzero((ctrl.tick < 0) & (late.tick < 0) & first(raw, ANCHOR))
            if len(k):
                save_prefix.copy_lanes(b, k)
        o = b.ep.observe()
        image = delivered(e)
        slots = b.ep.slots(o)
        if scheduler is not None:
            slots = scheduler.step(o, image, slots)
        d = b.agent.decide(o, slots)
        cmd = ctrl.step(o, image, d.cmd)
        if record:
            k = ctrl.recent
            if len(k):
                y[k, 0] = labels(b, o, ctrl, k, 0)
            k = np.flatnonzero(o.active & (late.tick == e.ticks))
            if len(k):
                x2[k] = vector(o, late.memory, k, d.cmd)
                y[k, 1] = labels(b, o, ctrl, k, 1)
        if nominal_second:
            cmd = np.where((late.tick >= 0)[:, None], d.cmd, cmd)
        e.step(cmd, d.slots)
    r = dict(
        tick=ctrl.tick,
        choice=ctrl.choice,
        late_tick=late.tick,
        late_slow=late.selected,
        late_sign=late.sign,
        metrics=metrics(e),
    )
    if record:
        r.update(state=ctrl.x, second=x2, forecast=y)
    return r


def forks(b, scheduler=None):
    n = b.e.n
    start = b.take(np.arange(n))
    start.agent.hidden = torch.zeros(1, n, H)
    base = flight(b, constant(0), start, True, scheduler)
    live = base["tick"] >= 0
    start.copy_lanes(b, np.flatnonzero(~live))
    np.testing.assert_array_equal(start.e.status == 0, live)
    np.testing.assert_array_equal(start.e.ticks[live], base["tick"][live])
    branches = [base]
    for j in range(1, len(ARMS)):
        trial = start.take(np.arange(n))
        # The scheduling option, if present, must have finished before the fork.
        data = flight(trial, constant(j))
        np.testing.assert_array_equal(data["metrics"][~live], base["metrics"][~live])
        np.testing.assert_array_equal(data["tick"], base["tick"])
        np.testing.assert_array_equal(data["choice"], live * j)
        branches.append(data)
    result = {k: base[k] for k in ("tick", "state", "second", "forecast")}
    for key in ("metrics", "late_tick", "late_slow", "late_sign"):
        result[key] = np.stack([r[key] for r in branches], axis=1)
    return result


def worker(arg):
    job, run = arg
    split, s, g, m = job
    torch.set_num_threads(1)
    index = ids(split, s)
    if run == "online":
        from .decision import load_policy

        policy = load_policy()
    if run == "reuse":
        from .runtime import reuse

        policy = reuse(Bounded(1))
    parts = []
    for chunk in blocks(index):
        b = world(*job, chunk)
        parts.append(forks(b) if run == "fork" else flight(b, policy))
    data = {k: np.concatenate([r[k] for r in parts]) for k in parts[0]}
    save(dest(run, *job), layouts=index, **data)


def execute(task, todo, workers):
    with ProcessPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(task, todo), 1):
            if i == 1 or i % 10 == 0 or i == len(todo):
                print(i, len(todo), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("splits", nargs="+", choices=list(SPLITS))
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--resume", action="store_true")
    option = p.add_mutually_exclusive_group()
    option.add_argument("--online", action="store_true")
    option.add_argument("--reuse", action="store_true")
    args = p.parse_args()
    run = "reuse" if args.reuse else ("online" if args.online else "fork")
    todo = [
        (job, run)
        for job in chain.from_iterable(jobs(name) for name in args.splits)
        if not args.resume or not dest(run, *job).exists()
    ]
    execute(worker, todo, args.workers)
