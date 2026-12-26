"""Load aligned common-prefix outcomes. Keep set, seed and geometry together."""

from dataclasses import dataclass
import numpy as np
from .spec import SEEDS, ids, path
from ..dynamic.repeat_world import FACTORIAL
from ..dynamic.evaluation_world import REGIMES
from ..risk.rollout import METRICS


@dataclass
class Records:
    x: np.ndarray
    tick: np.ndarray
    base: np.ndarray
    slow: np.ndarray

    @property
    def valid(self):
        return self.tick >= 0

    def flatten(self):
        k = self.valid
        return self.x[k], self.base[k], self.slow[k]


def check(x):
    if x.shape[-1] != len(METRICS) or not np.isfinite(x).all():
        raise ValueError("bad metrics")
    np.testing.assert_array_equal(x[..., 0] + x[..., 1] + x[..., 11], 1)
    np.testing.assert_array_equal(x[..., 6] >= 2.3, x[..., 7])
    assert (
        (x[..., 9] <= x[..., 4]) & (x[..., 4] <= 8) & (x[..., 3] <= x[..., 5])
    ).all()
    np.testing.assert_allclose(
        1 - x[..., 0] + 0.5 * np.minimum(1, x[..., 6] / 3) ** 2 + x[..., 2] / 150,
        x[..., 8],
        atol=1e-12,
    )


def read(split, distance):
    shape = (len(SEEDS), len(ids(split, 0)), len(FACTORIAL), len(REGIMES))
    result = Records(
        np.empty((*shape, 139), "f"),
        np.empty(shape, int),
        np.empty((*shape, len(METRICS))),
        np.empty((*shape, len(METRICS))),
    )
    for s in SEEDS:
        for i, m in enumerate(FACTORIAL):
            for j, g in enumerate(REGIMES):
                with np.load(path(split, s, g, m), allow_pickle=False) as f:
                    np.testing.assert_array_equal(f["layouts"], ids(split, s))
                    (k,) = np.flatnonzero(f["distances"] == distance)
                    for name, z in [
                        ("base", result.base),
                        ("slow", result.slow),
                        ("tick", result.tick),
                        ("state", result.x),
                    ]:
                        v = f[name]
                        z[s, :, i, j] = v if name == "base" else v[k]
    check(result.base)
    check(result.slow)
    absent = ~result.valid
    np.testing.assert_array_equal(result.base[absent], result.slow[absent])
    assert (result.x[absent] == 0).all() and np.isfinite(result.x).all()
    assert (result.x[..., 22][~absent] * 6 <= distance + 1e-5).all()
    return result
