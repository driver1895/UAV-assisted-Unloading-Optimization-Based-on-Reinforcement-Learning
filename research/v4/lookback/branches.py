"""Read public histories and replay the nine roots with causal geometric follow-up."""

import numpy as np

from ..braking.safety import terminal
from ..decision.options import fixed
from ..replan.tree import Flight
from ..timing.experiment import METRICS, PARENT
from ..twostep.live import Navigator
from ..twostep.physics import A
from ..twostep.policy import rule
from ..twostep.tree import first, start
from ..twostep.world import environment, SERVICE
from .records import Receipts, DEPTH, FIELDS

FUTURES = np.array([(i, j) for i in SERVICE for j in SERVICE])


def prefix(s):
    env = environment(s)
    parent = Flight(env, fixed(*PARENT))
    saved = parent.take(np.arange(env.n), fixed(*PARENT))
    memory = Receipts(env.n)
    seen = np.zeros(env.n, bool)
    history = np.zeros((env.n, DEPTH, len(FIELDS)), "f")
    while (env.status == 0).any():
        obs = env.observe()
        memory.observe(obs)
        k = np.flatnonzero(first(obs) & ~seen)
        if len(k):
            saved.save(parent, k)
            history[k] = memory.previous(obs, k)
            seen[k] = True
        env.step(*parent.ctrl.step(obs))
    final = terminal(env)
    rows = np.flatnonzero(seen)
    if not len(rows):
        raise ValueError("block without a first decision")
    snap = saved.take(rows, fixed(*PARENT))
    x, _ = start(snap.take(np.arange(len(rows)), fixed(*PARENT)))
    roots = dict(row=rows, t1=snap.e.ticks.copy(), x1=x, history=history[rows])
    return {k: final[k] for k in METRICS}, roots, snap


class ForcedRoot:
    def __init__(self, action, cfg):
        self.action, self.cfg = action, cfg

    def choose(self, x, stage):
        if stage == 0:
            if len(x) != len(self.action):
                raise ValueError("incomplete root batch")
            return self.action
        return rule(x, stage, self.cfg)


def follow(snapshot, cfg, vary_service=False, width=324):
    # Order is layout, then future, then early action. All forks start before
    # consuming the current observation, so each controller observes it once.
    n = snapshot.e.n
    count = len(FUTURES) if vary_service else 1
    blocks = []
    for offset in range(0, n * count * A, width):
        index = np.arange(offset, min(offset + width, n * count * A))
        flight = snapshot.take(index // (A * count), fixed(*PARENT))
        env = flight.e
        if vary_service:
            if (
                (env.budget != 8).any()
                or (env.spent != 6).any()
                or (env.pending >= 0).any()
            ):
                raise ValueError(
                    "service intervention outside the open two-shot window"
                )
            env.plan[:, -2:] = FUTURES[index // A % count]
        pilot = Navigator(env.n, ForcedRoot(index % A, cfg))
        pilot.ctrl = flight.ctrl
        while (env.status == 0).any():
            env.step(*pilot.step(env.observe()))
        np.testing.assert_array_equal(pilot.choice[:, 0], index % A)
        final = terminal(env)
        blocks.append(
            dict(
                **{k: final[k] for k in METRICS}, choice=pilot.choice, times=pilot.times
            )
        )
    shape = (n, count, A) if vary_service else (n, A)
    return {
        k: np.concatenate([b[k] for b in blocks]).reshape(*shape, *v.shape[1:])
        for k, v in blocks[0].items()
    }
