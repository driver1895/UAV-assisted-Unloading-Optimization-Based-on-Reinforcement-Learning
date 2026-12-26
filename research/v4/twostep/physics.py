"""Small native extension with the exact 4.9G servo and independent y/z gains."""

import ctypes as ct
from functools import lru_cache
import numpy as np
from ..dynamic.scene import HZ, STRIDE, HORIZON
from ..timing.kernel import Scene
from .world import LAB

# Neutral index 4 for both action grids. Reuse early arrival speed only to the
# next legal decision. The neutral gains are identical to the 4.9G standard.
SLOT = np.repeat([0, 2, 4], 3)
SPEED = np.tile([1.95, 2.55, 3.05], 3)
AXES = np.array([(u, v) for u in (0.5, 1.0, 1.5) for v in (0.5, 1.0, 1.5)])
A, B, C = len(SLOT), 6, len(AXES)
NOMINAL = 4


@lru_cache(maxsize=1)
def native():
    if (HZ, STRIDE, HORIZON) != (200, 10, 3000):
        raise RuntimeError("unsupported integration clock")
    base = LAB / "build/twostep"
    path = next(
        (
            base / name
            for name in (
                "Release/aeronav49i.dll",
                "aeronav49i.dll",
                "libaeronav49i.so",
                "libaeronav49i.dylib",
            )
            if (base / name).exists()
        ),
        None,
    )
    if path is None:
        raise RuntimeError("build research/v4/twostep first")
    lib = ct.CDLL(str(path))
    if lib.two_version() != 4909:
        raise ValueError("wrong simulator")
    ints = np.ctypeslib.ndpointer(np.int32, flags=("C_CONTIGUOUS", "ALIGNED"))
    dbl = np.ctypeslib.ndpointer(np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    lib.two_roll.argtypes = [ct.c_int] * 3 + [dbl, ints] + [dbl] * 6
    lib.two_roll.restype = None
    return lib


def integrate(e, prior, post):
    d = Scene(e.pose, e.ticks, prior, post, e.frame, e.path)
    t = post[..., 0]
    if np.any(
        (t != -1) & ((t < d.start[:, None]) | (t >= HORIZON) | (t % STRIDE != 0))
    ):
        raise ValueError("invalid feedback tick")
    y = np.empty((d.n, B, C, 4))
    native().two_roll(
        d.n, d.stride, C, AXES, d.start, d.pose, d.pre, d.post, d.frame, d.path, y
    )
    if not np.isfinite(y).all() or not np.isin(y[..., 0], (1, 2, 3, 4)).all():
        raise ValueError("invalid branch")
    return y
