"""4.9I-only random namespace. The previous 4.9H flights remain byte-for-byte unchanged."""

from pathlib import Path
import numpy as np
from ..decision.spec import LAB, sha
from ..decision.frontend import Relative
from ..decision.world import jerk
from ..dynamic.scene import HZ, STRIDE, Case
from ..dynamic.perturb import distort, warp_lane
from ..dynamic.evaluation_world import make_fleet
from ..dynamic.reflection import ReflectionFleet
from ..window.spec import CONDITIONS
from ..window.world import random_acceleration, stop_go, locations
from ..window.disturbance import turn, impulse
from ..joint.world import spline, mixture
from ..replan.spec import gust, part, PANELS, SOURCE, SEEDS
from ..timing.spec import WAIT

ROOT = LAB / "research/results49i"
LOCAL = LAB / "runs/49i"
HERE = Path(__file__).parent
BLOCK = 160
SPLITS = {
    "probe": (51000001, 320),
    "train": (52000001, 12800),
    "valid": (53000001, 1920),
    "test": (54000001, 9600),
}
SERVICE = np.array([100, 200, 300]) * HZ // 1000
__all__ = ["part", "sha", "WAIT", "SEEDS", "PANELS"]


def design(split):
    first, n = SPLITS["test" if split == "six" else split]
    rng = np.random.default_rng([49601, first])
    panels = SOURCE if split in ("train", "valid") else PANELS
    z = np.concatenate([rng.permutation(BLOCK) for _ in range(n // BLOCK)])
    v = rng.integers(3, size=(n, 8))
    pick = np.maximum.accumulate((rng.random(v.shape) >= 0.8) * np.arange(8), axis=1)
    budget = np.full(n, 6 if split == "six" else 8)
    if split == "train":
        budget = np.array([6, 7, 8, 8])[z // 40]
    return dict(
        keys=first + np.arange(n),
        panels=np.array(panels)[z // 4 % len(panels)],
        codes=z % 4,
        budget=budget,
        plan=SERVICE[np.take_along_axis(v, pick, axis=1)],
    )


class Queue(ReflectionFleet):
    frontend = "support"

    def _capture(self, k, masked):
        self.service[k, self.ticks[k] // STRIDE] = self.plan[k, self.spent[k]]
        super()._capture(k, masked)
        for i in k:
            # Paired rays at the same pose/time share noise. Old stream IDs were <17M.
            distort(
                self.cases[i].seed,
                self.ticks[i],
                self.pending_end[i],
                self.pending_hit[i],
                self.heavy[i],
            )

    def reset(self, *args):
        raise RuntimeError("construct a fresh queue")


def environment(s):
    keys, panels, codes, plan = (s[k] for k in ("keys", "panels", "codes", "plan"))
    if (
        keys.ndim != 1
        or not len(keys)
        or keys.dtype.kind not in "iu"
        or keys.min() < 50000000
        or panels.shape != keys.shape
        or codes.shape != keys.shape
        or not np.isin(panels, SOURCE + PANELS).all()
        or not np.isin(codes, np.arange(4)).all()
        or plan.shape != (len(keys), 8)
        or s["budget"].shape != keys.shape
        or not np.isin(s["budget"], [6, 7, 8]).all()
        or not np.isin(plan, SERVICE).all()
    ):
        raise ValueError("invalid two-step scenario")
    items = [
        (CONDITIONS[c][0], Case(int(x), "sway", 200, int(b)))
        for x, c, b in zip(keys, codes, s["budget"], strict=True)
    ]
    e, _ = make_fleet(items, "native", False, fleet_type=Queue)
    e.track = Relative(e.n)
    e.plan = plan.copy()
    e.heavy = np.array([CONDITIONS[c][1] in ("heavy", "intense") for c in codes])
    for i, (x, p, c) in enumerate(zip(keys, panels, codes, strict=True)):
        if p == "id":
            if CONDITIONS[c][1] in ("combined", "intense"):
                warp_lane(e, i, int(x))
        elif p == "shift":
            g = int(x) % 2
            e.frame[i, :, 0] = locations(x)
            e.path[i, :, g] = turn(x)[:, g]
            e.path[i, :, 1 - g] = impulse(x)[:, 1 - g]
        elif p == "mix":
            e.path[i], e.frame[i, :, 0], _ = mixture(x)
        else:
            e.path[i] = {
                "jerk": jerk,
                "gust": gust,
                "turn": turn,
                "accel": random_acceleration,
                "stops": stop_go,
                "spline": spline,
            }[p](x)
    return e
