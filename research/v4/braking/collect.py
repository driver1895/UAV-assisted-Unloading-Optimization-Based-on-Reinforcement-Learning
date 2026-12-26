"""Full online rollouts from a shared pre-action state. CPU only."""

import argparse
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from time import perf_counter
import numpy as np
import torch

from ..approach.collect import flight
from ..approach.decision import load_policy
from ..approach.runtime import constant
from ..approach.stable import RowCorrection
from ..approach.spec import save
from ..dynamic.options import delivered
from ..dynamic.inputs import H
from ..dynamic.historical import replay
from ..dynamic.repeat_world import RepeatedSensor, sensor
from ..dynamic.scene import HZ
from ..intervention.features import models
from ..intervention.runtime import Bounded
from ..intervention.vertical_data import blocks
from ..risk.fork import Batch
from ..risk.world import sample, SOURCE
from .actions import action
from .safety import terminal
from .spec import ARMS, SPLITS, layouts, jobs, file


@lru_cache(maxsize=1)
def estimator():
    return RowCorrection(SOURCE / "height.npz")


class FixedEncoder(torch.nn.Module):
    """Keep convolution/reduction geometry invariant to simultaneous deliveries."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, x):
        width = 16
        chunks = []
        for group in x.split(width):
            block = x.new_zeros((width, *x.shape[1:]))
            block[: len(group)] = group
            chunks.append(self.encoder(block)[: len(group)])
        return torch.cat(chunks)


def world(job, ids, fleet_type=RepeatedSensor, *, archived=True):
    split, seed, mode, regime = job
    e = sensor(sample(ids, regime), mode, "native", fleet_type=fleet_type)
    e.frontend = "support"
    if archived:
        replay(e)
    if split in ("shift", "repair_shift"):
        e.service[:] = np.minimum(e.service + 9, 60)
        e.stream[:] = 13
    b = Batch(e, estimator(), models()[0], SOURCE, seed)
    model = deepcopy(b.agent.model)
    model.encoder = FixedEncoder(model.encoder)
    b.agent.model = model
    return b


def prefix(b):
    n = b.e.n
    start = b.take(np.arange(n))
    start.agent.hidden = torch.zeros(1, n, H)
    base = flight(b, constant(0), start, record=True)
    tick = base["tick"]
    valid = tick >= 0
    start.copy_lanes(b, np.flatnonzero(~valid))
    np.testing.assert_array_equal(start.e.status == 0, valid)
    np.testing.assert_array_equal(start.e.ticks[valid], tick[valid])
    choice = np.zeros(n, np.int8)
    if valid.any():
        choice[valid] = load_policy()(base["state"][valid])
    return start, tick, choice, terminal(b.e)


def rollout(b, tick, choice, arm):
    e = b.e
    ctrl = Bounded(e.n)
    ctrl.memory = b.motion.memory
    plane = e.track.x.copy()
    capped = np.zeros(e.n, bool)
    while (e.status == 0).any():
        o = b.ep.observe()
        d = b.agent.decide(o, b.ep.slots(o))
        cmd = ctrl.step(o, delivered(e), d.cmd)
        active = o.active & (tick >= 0) & (plane - o.xyz[:, 0] > -0.62)
        if active.any():
            age = (e.ticks - tick) / HZ
            v = action(cmd, active, choice, age, arm)
            if arm == "C":
                both = active & (choice >= 3) & (choice % 3 != 0)
                uncapped = action(cmd, active, choice, age, "U")
                capped |= both & (np.linalg.norm(uncapped, axis=1) > 2.10)
            cmd = v
        e.step(cmd, d.slots)
    return terminal(e), capped


def study(job, ids, check=False):
    start, tick, choice, base = prefix(world(job, ids))
    n = len(ids)
    results = [base]
    for arm in ARMS[1:]:
        r, cap = rollout(start.take(np.arange(n)), tick, choice, arm)
        if arm == "C":
            capped = cap
        results.append(r)
    data = dict(layouts=ids, tick=tick, choice=choice, capped=capped)
    for k in base:
        data[k] = np.stack([r[k] for r in results], axis=1)
    if check:
        for arm, j in zip(("O", "B", "V", "C"), (0, 1, 2, 4)):
            b = world(job, ids)

            def policy(x):
                a = load_policy()(x)
                return {"O": 0 * a, "B": 3 * (a // 3), "V": a % 3, "C": a}[arm]

            actual = flight(b, policy)
            np.testing.assert_array_equal(actual["tick"], tick)
            np.testing.assert_array_equal(
                actual["choice"],
                {"O": 0 * choice, "B": 3 * (choice // 3), "V": choice % 3, "C": choice}[
                    arm
                ],
            )
            direct = terminal(b.e)
            for k in base:
                np.testing.assert_allclose(
                    direct[k], data[k][:, j], atol=1e-6, rtol=0, err_msg=k
                )
    return data


def worker(job):
    torch.set_num_threads(1)
    parts = [
        study(job, ids, check=job[0] == "smoke") for ids in blocks(layouts(job[0]))
    ]
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    save(file(job), **data)
    return len(data["layouts"])


def run(task, todo, workers):
    t = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        count = 0
        for i, n in enumerate(pool.map(task, todo), 1):
            count += n
            if i in (1, len(todo)) or i % 5 == 0:
                print(
                    f"{i}/{len(todo)}  {count} pairs  {perf_counter() - t:.1f}s",
                    flush=True,
                )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=SPLITS, nargs="+")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    todo = [
        j
        for s in args.split
        for j in jobs(s)
        if not args.resume or not file(j).exists()
    ]
    run(worker, todo, args.workers)


if __name__ == "__main__":
    main()
