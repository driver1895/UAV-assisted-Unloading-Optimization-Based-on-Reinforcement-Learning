"""Independent scenario catalogue. Only the simulator sees event timestamps and motion IDs."""

from pathlib import Path
import numpy as np
from ..decision.world import world
from ..decision.spec import LAB, sha
from ..dynamic.scene import HZ, STRIDE, START
from ..window.world import STEPS, EXTENT
from ..conditional.world import Mixed

ROOT = LAB / "research/results49f"
HERE = Path(__file__).parent
RUN = LAB / "runs/49f"
SOURCE = ("id", "accel", "stops", "mix", "jerk")
PANELS = ("id", "accel", "stops", "jerk", "turn", "shift", "spline", "gust")
SPLITS = {
    "probe": (800001, 640),
    "fit": (802001, 12800),
    "dev": (816001, 1920),
    "train": (820001, 12800),
    "valid": (834001, 1920),
}
SEEDS = tuple(range(5))


def cohort(split):
    first, n = SPLITS[split]
    rng = np.random.default_rng([49201, first])
    # Each block balances motion, sensor condition, and four stable/four interrupted groups.
    z = np.concatenate([rng.permutation(160) for _ in range(n // 160)])
    c = z % 4
    h = z // 20
    times = np.where(h < 4, -1, rng.integers(10, 47, n) * 20)
    return dict(
        keys=first + np.arange(n),
        panels=np.array(SOURCE)[z // 4 % 5],
        codes=c,
        budget=np.where(h < 4, h + 6, 8),
        shock=times,
    )


def part(a, k):
    return {name: v[k] for name, v in a.items()}


def gust(key):
    """New holdout. A damped, coupled response to correlated gusts and sporadic lateral pushes."""
    rng = np.random.default_rng([49202, int(key)])
    n = (STEPS + STRIDE - 1) // STRIDE + 1
    loads = rng.normal(size=(n, 2, 2))
    impulses = (rng.random((n, 2, 1)) < 0.038) * rng.normal(size=(n, 2, 2))
    p = rng.uniform(-0.65, 0.65, (2, 2))
    v = rng.uniform(-0.6, 0.6, (2, 2))
    wind = np.zeros((2, 2))
    path = [p.copy()]
    for i in range(n - 1):
        wind = 0.80 * wind + 0.6 * loads[i]
        cross = np.column_stack((-v[:, 1], v[:, 0]))
        v = np.clip(
            v
            + 0.05 * (5.2 * wind - 5 * p - 1.8 * v + 1.3 * cross)
            + 0.86 * impulses[i],
            -2.25,
            2.25,
        )
        p = p + 0.05 * v
        path.append(p)
    k = np.arange(STEPS) // STRIDE
    frac = (np.arange(STEPS) % STRIDE / STRIDE)[:, None, None]
    a = np.stack(path)
    return START[1:] + EXTENT * np.tanh(a[k] * (1 - frac) + a[k + 1] * frac)


class BudgetFleet(Mixed):
    def step(self, *args, **kwargs):
        out = super().step(*args, **kwargs)
        k = (self.shock == self.ticks) & (self.status == 0) & ~self.released
        if k.any():
            reserved = self.spent[k] + (self.reserved[k] >= 0)
            self.budget[k] = np.maximum(self.budget[k] - 2, reserved)
            self.released[k] = True
        return out


def fleet(keys, panels, codes, budget, shock, engine="native"):
    if not (
        keys.shape == panels.shape == codes.shape == budget.shape == shock.shape
        and keys.ndim == 1
    ):
        raise ValueError("unaligned assignment")
    if not np.isin(panels, SOURCE + PANELS).all():
        raise ValueError("invalid motion assignment")
    if shock.dtype.kind not in "iu" or np.any(
        (shock != -1) & ((shock <= 0) | (shock % 20 != 0) | (budget != 8))
    ):
        raise ValueError("invalid withdrawal")
    alt = panels == "gust"
    e = world(keys, np.where(alt, "id", panels), codes, budget, engine=engine)
    for i in np.flatnonzero(alt):
        e.path[i] = gust(keys[i])
    obj = BudgetFleet.__new__(BudgetFleet)
    obj.__dict__.update(vars(e))
    obj.shock = shock.copy()
    obj.released = np.zeros(len(keys), bool)
    return obj


def provenance():
    from ..decision.freeze import LOCK
    from ..decision.spec import identity

    return dict(parent=sha(LOCK), sim=identity(), spec=sha(__file__), hz=HZ)
