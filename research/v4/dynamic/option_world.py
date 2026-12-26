"""Perturbations held out from option training. Reuse the original paired noise stream."""

import numpy as np
from .evaluation_world import make_fleet
from .perturb import environment
from .reflection import ReflectionFleet
from .scene import CFG

BASE_MODES = ("clean", "noise", "combined", "heavy")
SHIFT_MODES = ("range_only", "holes_only", "continuous")


def rates(profile, seed):
    if profile == "range_only":
        return 1.0, 0.0
    if profile == "holes_only":
        return 0.0, 0.03
    if profile == "continuous":
        return tuple(
            np.random.default_rng([609, seed]).uniform([0.0, 0.0], [1.5, 0.08])
        )
    raise ValueError(profile)


class SeparateSensor(ReflectionFleet):
    profile = None

    def _capture(self, k, masked):
        super()._capture(k, masked)
        for i in k:
            seed = self.cases[i].seed
            mult, prob = rates(self.profile, seed)
            end, hit = self.pending_end[i], self.pending_hit[i]
            rng = np.random.default_rng([604, seed, int(self.ticks[i])])
            delta = rng.normal(size=len(end)) * (0.005 + 0.003 * end) * mult
            end[hit] = np.clip(end[hit] + delta[hit], CFG.near, CFG.far)
            missing = rng.random(len(end)) < prob
            end[missing] = 0
            hit[missing] = False

    def _fresh_batch(self, cases):
        f = SeparateSensor(
            cases, self.engine, self.voxels is not None, self.track.prior
        )
        f.profile = self.profile
        return f


def world(items, mode, engine, *, return_info=False):
    if mode in BASE_MODES:
        return environment(
            items, mode, engine, frontend="plane", return_info=return_info
        )
    if mode not in SHIFT_MODES:
        raise ValueError(mode)
    e, info = make_fleet(items, engine, True, fleet_type=SeparateSensor)
    e.frontend = "plane"
    e.profile = mode
    return (e, info) if return_info else e
