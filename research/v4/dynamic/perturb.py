"""NumPy-only reproducible range perturbations and independent motion clocks."""

import numpy as np
from .reflection import ReflectionFleet
from .evaluation_world import make_fleet
from .scene import HZ, HORIZON, CFG

CONDITIONS = ("clean", "warp", "noise", "combined", "heavy")


def distort(seed, tick, end, hit, heavy=False):
    # End=0 is unobserved. End=far with hit=False is a clear ray.
    rng = np.random.default_rng([604, seed, int(tick)])
    delta = rng.normal(size=len(end)) * (0.005 + 0.003 * end)
    if heavy:
        delta *= 1.5
    end[hit] = np.clip(end[hit] + delta[hit], CFG.near, CFG.far)
    missing = rng.random(len(end)) < (0.08 if heavy else 0.03)
    end[missing] = 0.0
    hit[missing] = False


class SensorFleet(ReflectionFleet):
    heavy = False

    def _capture(self, k, masked):
        super()._capture(k, masked)
        for i in k:
            distort(
                self.cases[i].seed,
                self.ticks[i],
                self.pending_end[i],
                self.pending_hit[i],
                self.heavy,
            )

    def _fresh_batch(self, cases):
        f = SensorFleet(cases, self.engine, self.voxels is not None, self.track.prior)
        f.heavy = self.heavy
        return f


def warping(seed):
    phase = np.random.default_rng([605, seed]).uniform(0, 2 * np.pi, 2)
    t = np.arange(HORIZON + 1)[:, None] / HZ
    w = HZ * (t + 0.4 * (np.sin(t * (2 * np.pi / 5) + phase) - np.sin(phase)))
    w[0] = 0.0
    w[-1] = HORIZON
    return w


def environment(
    items, condition, engine, spatial=True, *, frontend="legacy", return_info=False
):
    if condition not in CONDITIONS:
        raise ValueError(condition)
    cls = (
        SensorFleet if condition in ("noise", "combined", "heavy") else ReflectionFleet
    )
    e, info = make_fleet(items, engine, spatial, fleet_type=cls)
    e.frontend = frontend
    if condition == "heavy":
        e.heavy = True
    if condition in ("warp", "combined"):
        for i, (_, case) in enumerate(items):
            warp_lane(e, i, case.seed)
    return (e, info) if return_info else e


def warp_lane(e, i, seed):
    sample = warping(seed)
    left = np.floor(sample).astype(int)
    g = np.arange(2)[None, :]
    a = e.path[i, left, g]
    b = e.path[i, left + 1, g]
    e.path[i, : HORIZON + 1] = a + (b - a) * (sample - left)[..., None]
