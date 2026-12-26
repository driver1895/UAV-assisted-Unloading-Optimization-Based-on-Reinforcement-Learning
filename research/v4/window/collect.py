"""Collect genuine gate decisions and actual continuous-sweep first-contact labels."""

import argparse
import numpy as np
import torch
from ..approach.spec import save
from ..approach.decision import load_policy
from ..braking.actions import HalfBrake
from ..braking.collect import run
from ..braking.safety import terminal
from ..dynamic.options import delivered
from ..dynamic.scene import CFG
from ..intervention.vertical_data import blocks
from .packet import decisions, WIDTH
from .world import build
from .spec import jobs, ids, dest, SETS
from .lock import verify


def labels(e, planes, position, ticks):
    """Evaluation only. Every true collision gets a class even if detection failed."""
    left = e.frame[:, :, 0] - CFG.radius
    span = e.frame[:, :, 1] + 2 * CFG.radius
    progress = (e.pose[:, 0:1] - left) / span
    hit = (e.status[:, None] == 2) & (e.passed[:, None] == np.arange(2))
    if ((progress[hit] < -1e-7) | (progress[hit] > 1 + 1e-7)).any():
        raise ValueError("collision outside assigned slab")
    cls = np.where(progress * span <= 1e-7, 0, np.ceil(progress * 4).clip(1, 4))
    target = np.where(
        hit, cls, np.where(e.passed[:, None] > np.arange(2), 5, -1)
    ).astype(np.int8)
    fired = ticks >= 0
    match = fired & (abs(planes - e.frame[:, :, 0]) <= 0.40) & (position < left)
    wrong = fired & (abs(planes - e.frame[:, :, 0]) > 0.40)
    approach = e.pose[:, 0:1] >= e.frame[:, :, 0] - 0.9
    return dict(
        target=target,
        match=match,
        wrong=wrong,
        approach=approach,
        progress=np.where(hit, progress, -1).astype("f"),
    )


def flight(b, policy, observer=None, *, controller=HalfBrake):
    e = b.e
    ctrl = controller(e.n, policy)
    state = np.zeros((e.n, 2, WIDTH), "f")
    position = np.zeros((e.n, 2))
    while (e.status == 0).any():
        o = b.ep.observe()
        d = b.agent.decide(o, b.ep.slots(o))
        cmd = ctrl.step(o, delivered(e), d.cmd)
        for k, g, x in decisions(o, ctrl, cmd):
            state[k, g] = x
            if observer is not None:
                observer(k, g, x)
            position[k, g] = o.xyz[k, 0]
        e.step(cmd, d.slots)
    ticks = np.stack([ctrl.tick, ctrl.late.tick], 1)
    planes = np.stack([ctrl.plane, ctrl.late.plane], 1)
    return dict(
        **terminal(e),
        **labels(e, planes, position, ticks),
        state=state,
        tick=ticks,
        planes=np.where(ticks >= 0, planes, 0).astype("f"),
        frame=e.frame[:, :, 0].astype("f"),
        ordinal=e.track.ordinal,
    )


def worker(job):
    torch.set_num_threads(1)
    index = ids(job[0], job[3])
    policy = load_policy()
    parts = [flight(build(job, g), policy) for g in blocks(index)]
    save(
        dest(job),
        layouts=index,
        **{k: np.concatenate([p[k] for p in parts]) for k in parts[0]},
    )
    return len(index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", nargs="+", choices=SETS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if "test" in args.split:
        verify()
    todo = [
        j
        for s in args.split
        for j in jobs(s)
        if not args.resume or not dest(j).exists()
    ]
    run(worker, todo, args.workers)
