"""Matched sensor loads, stationary-x gates and world schedules. No policy arguments here."""

from functools import lru_cache
import numpy as np
from ..dynamic.evaluation_world import make_fleet
from ..dynamic.perturb import distort, warp_lane
from ..dynamic.reflection import ReflectionFleet
from ..dynamic.repeat_world import noise_key
from ..dynamic.scene import Case
from ..dynamic.target_world import Episode
from ..approach.stable import RowCorrection
from ..window.spec import CONDITIONS
from ..window.world import locations, random_acceleration, stop_go
from ..window.disturbance import turn, impulse
from .spec import SOURCE, SOURCES, PANELS


@lru_cache(maxsize=1)
def corrector():
    return RowCorrection(SOURCE / "height.npz")


def episode(e):
    return Episode(e, corrector(), True)


class Mixed(ReflectionFleet):
    frontend = "support"

    def _capture(self, k, masked):
        super()._capture(k, masked)
        for i in k:
            key = noise_key(
                self.cases[i].seed, int(self.stream[i]), self.ticks[i], self.spent[i]
            )
            distort(*key, self.pending_end[i], self.pending_hit[i], self.heavy[i])

    def reset(self, *args):
        raise RuntimeError("fresh flight batch required")


def fleet(layouts, panels, conditions, engine="native"):
    layouts = np.asarray(layouts)
    if (
        layouts.ndim != 1
        or layouts.dtype.kind not in "iu"
        or not len(layouts)
        or (layouts >= 1000000).any()
    ):
        raise ValueError("invalid scenario identifiers")
    cases = np.broadcast_to(panels, layouts.shape)
    codes = np.broadcast_to(conditions, layouts.shape)
    if (
        not np.isin(cases, PANELS).all()
        or not np.isin(codes, np.arange(len(CONDITIONS))).all()
    ):
        raise ValueError("invalid motion or sensor condition")
    items = [
        (CONDITIONS[int(c)][0], Case(int(x), "sway", 200, 8))
        for x, c in zip(layouts, codes)
    ]
    e, _ = make_fleet(items, engine, True, fleet_type=Mixed)
    e.frontend = "support"
    e.heavy = np.zeros(e.n, bool)
    e.stream = np.zeros(e.n, int)
    for i, (x, f, c) in enumerate(zip(layouts, cases, codes)):
        mode = CONDITIONS[int(c)][1]
        e.heavy[i] = mode in ("heavy", "intense")
        if f == "id":
            if mode in ("combined", "intense"):
                warp_lane(e, i, int(x))
        elif f == "shift":
            e.frame[i, :, 0] = locations(x)
            g = int(x) % 2
            e.path[i, :, g] = turn(x)[:, g]
            e.path[i, :, 1 - g] = impulse(x)[:, 1 - g]
            e.stream[i] = 13
            e.service[i] = np.minimum(e.service[i] + 9, 60)
        else:
            e.path[i] = {
                "accel": random_acceleration,
                "stops": stop_go,
                "turn": turn,
                "impulse": impulse,
            }[f](x)
    return e


def train_rows(profile, seed, step):
    if step < 0 or step >= profile.updates or profile.batch % 12:
        raise ValueError("invalid update or batch balance")
    n = profile.batch
    keys = np.arange(profile.first + step * n, profile.first + (step + 1) * n)
    assignment = np.random.default_rng([49031, seed, step]).permutation(n) % 12
    return keys, np.array(SOURCES)[assignment // 4], assignment % 4
