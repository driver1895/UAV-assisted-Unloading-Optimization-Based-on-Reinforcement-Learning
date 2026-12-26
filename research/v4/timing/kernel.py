"""Checked bridge to the suffix integrator. Inputs are immutable arrays in native layout."""

import ctypes as ct
from functools import lru_cache
import numpy as np
from ..dynamic.scene import HORIZON, STRIDE
from .spec import LAB


@lru_cache(maxsize=1)
def native():
    root = LAB / "build/timing"
    f = next(
        (
            root / k
            for k in (
                "Release/aeronav49g.dll",
                "aeronav49g.dll",
                "libaeronav49g.so",
                "libaeronav49g.dylib",
            )
            if (root / k).exists()
        ),
        None,
    )
    if f is None:
        raise RuntimeError("build timing using CMake")
    lib = ct.CDLL(str(f))
    if lib.timing_version() != 4907:
        raise ValueError("wrong simulator")
    ints = np.ctypeslib.ndpointer(np.int32, flags=("C_CONTIGUOUS", "ALIGNED"))
    dbl = np.ctypeslib.ndpointer(np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    lib.timing_roll.argtypes = [ct.c_int, ct.c_int, ints, ints, dbl, ints, *([dbl] * 6)]
    lib.timing_roll.restype = None
    return lib


class Scene:
    def __init__(self, pose, ticks, prior, post, frame, path):
        n = len(pose)
        if n < 1 or n * (HORIZON + STRIDE + 1) * 4 >= 2**31:
            raise ValueError("unsafe native scene size")
        stride = HORIZON + STRIDE + 1

        def checked(v, shape):
            if np.shape(v) != shape or not np.isfinite(v).all():
                raise ValueError("invalid scene tensor")
            return np.ascontiguousarray(v, np.float64)

        if (
            ticks.shape != (n,)
            or ticks.dtype.kind not in "iu"
            or np.any((ticks < 0) | (ticks >= HORIZON) | (ticks % STRIDE != 0))
        ):
            raise ValueError("invalid physics clock")
        self.start = np.ascontiguousarray(ticks, np.int32)
        self.pose = checked(pose, (n, 21))
        self.pre = checked(prior, (n, 30))
        self.post = checked(post, (n, 6, 30)).reshape(-1, 30)
        self.frame = checked(frame, (n, 2, 4))
        self.path = checked(path, (n, stride, 2, 2))
        self.n = n
        self.stride = stride

    def simulate(self, row, slot, gain):
        row, slot, gain = np.broadcast_arrays(row, slot, gain)
        if (
            row.dtype.kind not in "iu"
            or slot.dtype.kind not in "iu"
            or np.any((row < 0) | (row >= self.n))
            or np.any((slot < 0) | (slot >= 6))
            or not np.isfinite(gain).all()
            or np.any((gain < 0) | (gain > 2))
        ):
            raise ValueError("invalid trajectory choice")
        flat = np.ascontiguousarray(row.ravel(), np.int32)
        k = np.ascontiguousarray(flat * 6 + slot.ravel(), np.int32)
        g = np.ascontiguousarray(gain.ravel(), float)
        y = np.empty((len(flat), 8))
        native().timing_roll(
            len(flat),
            self.stride,
            flat,
            k,
            g,
            self.start,
            self.pose,
            self.pre,
            self.post,
            self.frame,
            self.path,
            y,
        )
        if not np.isfinite(y).all() or not np.isin(y[:, 0], (1, 2, 3, 4)).all():
            raise ArithmeticError("corrupt outcomes")
        return y.reshape(*row.shape, 8)
