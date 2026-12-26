"""Mixed sensing and motion loads for simultaneous training on the target domain."""

from itertools import product
import numpy as np
from .env import WAITS
from .evaluation_world import REGIMES, make_fleet
from .height import History
from .option_world import BASE_MODES, SHIFT_MODES, world
from .options import OptionState, delivered
from .perturb import distort, warp_lane
from .reflection import ReflectionFleet
from .scene import Case

SPLITS = {
    "warm": (41801, 72),
    "train": (42001, 768),
    "dev": (42801, 64),
    "test": (43001, 256),
    "shift": (43401, 128),
}
COMBINATIONS = tuple(product(BASE_MODES, REGIMES))


def population(split):
    start, n = SPLITS[split]
    return [
        (regime, Case(i, "sway", 200, 8))
        for regime in REGIMES
        for i in range(start, start + n)
    ]


def curriculum(split, seed):
    if split not in ("warm", "train"):
        raise ValueError("training split required")
    start, n = SPLITS[split]
    rng = np.random.default_rng([9031, seed, int(split == "train")])
    order = rng.permutation(n)
    groups = []
    for ix, (mode, regime) in enumerate(COMBINATIONS):
        # Rotate the eight assigned conditions. Each physical layout draws
        # two of the four sensor profiles for each geometric/load condition.
        ids = order if split == "warm" else order[(np.arange(n) - ix) % 16 < 8]
        subsets = rng.permutation(ids).reshape(-1, 6)
        groups.append(
            [
                [(mode, regime, Case(start + int(i), "sway", 200, 8)) for i in sub]
                for sub in subsets
            ]
        )
    batches = []
    for batch in zip(*groups):
        examples = sum(batch, [])
        batches.append([examples[i] for i in rng.permutation(len(examples))])
    return batches


class MixedFleet(ReflectionFleet):
    """One condition per lane, fixed for the complete episode."""

    def _capture(self, k, masked):
        super()._capture(k, masked)
        for i in k:
            mode = self.condition[i]
            if mode != "clean":
                distort(
                    self.cases[i].seed,
                    self.ticks[i],
                    self.pending_end[i],
                    self.pending_hit[i],
                    mode == "heavy",
                )

    def reset(self, idx, cases):
        raise RuntimeError(
            "rebuild this whole-episode batch to assign its next profiles"
        )


def mixed(items, engine):
    if any(mode not in BASE_MODES for mode, g, c in items):
        raise ValueError("invalid training profile")
    e, _ = make_fleet(
        [(g, c) for _, g, c in items], engine, True, fleet_type=MixedFleet
    )
    e.frontend = "plane"
    e.condition = np.array([m for m, _, _ in items])
    for i, (mode, _, case) in enumerate(items):
        if mode == "combined":
            warp_lane(e, i, case.seed)
    return e


class Episode:
    """Common causal observation and optional fixed scheduling path."""

    def __init__(self, fleet, estimator, fixed):
        self.fleet = fleet
        self.estimator = estimator
        self.history = History(fleet.n)
        self.state = OptionState(fleet.n) if fixed else None
        self.code = np.tile([[1, 0]], (fleet.n, 1)) if fixed else None

    def observe(self):
        return self.estimator.apply(self.fleet.observe(), self.history)

    def slots(self, o):
        if self.state is None:
            return None
        return self.state.choose(o, delivered(self.fleet), fixed=self.code)


def evaluate(model, estimator, sample, mode, engine, fixed):
    e = world(sample, mode, engine)
    # A shadow DT rule receives the same causal inputs. Count differences on
    # this policy's own states without feeding them to a learning-based pilot.
    episode = Episode(e, estimator, True)
    decisions = np.zeros(e.n, int)
    changed = np.zeros(e.n, int)
    offset = np.zeros(e.n, int)
    while (e.status == 0).any():
        o = episode.observe()
        reference = episode.slots(o)
        decision = model.decide(o, reference if fixed else None)
        take = o.eligible
        assert np.array_equal(take, decision.slots >= 0)
        decisions += take
        changed += decision.slots != reference
        offset[take] += np.abs(WAITS[decision.slots[take]] - WAITS[reference[take]]) * 5
        e.step(decision.cmd, decision.slots)
    return [
        dict(
            **r,
            events=int(decisions[i]),
            different=int(changed[i]),
            difference_ms=int(offset[i]),
        )
        for i, r in enumerate(e.metrics())
    ]


def modes(split):
    return SHIFT_MODES if split == "shift" else BASE_MODES
