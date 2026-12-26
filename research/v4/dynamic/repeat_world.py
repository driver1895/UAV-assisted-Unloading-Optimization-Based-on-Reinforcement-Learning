"""Sensor noise coupling for paired replays, without training dependencies."""

import numpy as np
from .evaluation_world import make_fleet
from .perturb import distort, warp_lane
from .reflection import ReflectionFleet

MODES = ("combined", "heavy")
FACTORIAL = ("noise", "combined", "heavy", "intense")
COUPLINGS = ("time", "rank")
REPEATS = 8
FIRST = 44001
COUNT = 192
SIZE = 96
OUTPUTS = (
    "outcome",
    "success",
    "seconds",
    "shots",
    "busy",
    "delivered",
    "useful",
    "passed",
    "steps",
)
STREAMS = [
    (0, "original", 0),
    *[
        (1 + g * REPEATS + k, c, k)
        for g, c in enumerate(COUPLINGS)
        for k in range(REPEATS)
    ],
]


def noise_key(seed, stream, tick, rank):
    """Stream 0 is precisely the old sensor; all other streams have distinct seeds."""
    if not 0 <= stream <= 2 * REPEATS or not 0 <= seed < 1000000:
        raise ValueError("invalid stream")
    return int(seed + 1000000 * stream), int(tick if stream <= REPEATS else rank)


class RepeatedSensor(ReflectionFleet):
    def _capture(self, k, masked):
        super()._capture(k, masked)
        for i in k:
            key = noise_key(
                self.cases[i].seed, int(self.stream[i]), self.ticks[i], self.spent[i]
            )
            distort(*key, self.pending_end[i], self.pending_hit[i], self.heavy)

    def reset(self, idx, cases):
        raise RuntimeError("create fresh tasks for a new prefix")


def sensor(items, mode, engine, *, fleet_type=RepeatedSensor):
    if mode not in FACTORIAL:
        raise ValueError(mode)
    e, _ = make_fleet(items, engine, True, fleet_type=fleet_type)
    e.frontend = "plane"
    e.heavy = mode in ("heavy", "intense")
    e.stream = np.zeros(e.n, int)
    if mode in ("combined", "intense"):
        for i, (_, c) in enumerate(items):
            warp_lane(e, i, c.seed)
    return e
