"""Batched Flight backend. No compiler is required for the Python reference."""

from functools import lru_cache
from pathlib import Path
import ctypes as ct
from types import SimpleNamespace
import numpy as np
from ..flight import Flight, depth
from .scene import CFG, START, HORIZON, OUTCOMES, SIZE, StepWorld, STRIDE


@lru_cache
def native():
    root = Path(__file__).resolve().parents[3] / "build/dynamic"
    files = [
        root / "Release/aeronav43.dll",
        root / "libaeronav43.so",
        root / "libaeronav43.dylib",
        root / "aeronav43.dll",
    ]
    file = next((p for p in files if p.is_file()), None)
    if file is None:
        return None
    dll = ct.CDLL(str(file))
    if dll.an_version() != 4301:
        raise RuntimeError("Recompile the dynamic backend")
    ptr = np.ctypeslib.ndpointer
    D = ptr(np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    W = ptr(np.float64, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE"))
    ints = ptr(np.int32, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE"))
    B = ptr(np.uint8, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE"))
    dll.an_step.argtypes = [ct.c_int, W, ints, ints, D, D, D]
    dll.an_step.restype = None
    if hasattr(dll, "an_trace"):
        dll.an_trace.argtypes = [*dll.an_step.argtypes, W]
        dll.an_trace.restype = None
    dll.an_depth.argtypes = [
        ct.c_int,
        ct.c_int,
        D,
        D,
        D,
        ct.c_double,
        ct.c_double,
        W,
        B,
    ]
    dll.an_depth.restype = None
    return dll


def use_native(engine):
    if engine not in ("auto", "python", "native"):
        raise ValueError(engine)
    if engine == "python":
        return False
    found = native() is not None
    if not found and engine == "native":
        raise FileNotFoundError("Build research/v4/dynamic first or select python")
    return found


def initial(n):
    pose = np.zeros((n, 21))
    pose[:, :3] = START
    pose[:, 6:15] = np.eye(3).ravel()
    return pose, np.zeros(n, np.int32), np.zeros(n, np.int32)


def advance(pose, ticks, status, command, frame, centers, engine="auto", *, trace=None):
    n = len(pose)
    shapes = [(n, 21), (n,), (n,), (n, 4), (n, 2, 4), (n, STRIDE + 1, 2, 2)]
    if [a.shape for a in (pose, ticks, status, command, frame, centers)] != shapes:
        raise ValueError("invalid rigid body batch dimensions")
    if not np.isfinite(command).all():
        raise ValueError("nonfinite command")
    if trace is not None:
        if trace.shape != (n, STRIDE, 3) or trace.dtype != np.float64:
            raise ValueError("expected a float64 physics trace (n, STRIDE, 3)")
        trace.fill(np.nan)
    if use_native(engine):
        if trace is None:
            native().an_step(n, pose, ticks, status, command, frame, centers)
        else:
            if not hasattr(native(), "an_trace"):
                raise RuntimeError("Rebuild research/v4/dynamic for physics traces")
            native().an_trace(n, pose, ticks, status, command, frame, centers, trace)
        return
    for i in np.flatnonzero(status == 0):
        # Adapt the existing 6-DoF CPU integrator. Perception is handled outside this substep.
        s = Flight.__new__(Flight)
        s.cfg = CFG
        s.world = StepWorld(frame[i], centers[i])
        s.pos = pose[i, :3]
        s.vel = pose[i, 3:6]
        s.R = pose[i, 6:15].reshape(3, 3)
        s.omega = pose[i, 15:18]
        s.yaw, s.rate, s.dwell = pose[i, 18:]
        s.deadline = HORIZON
        s.tick = int(ticks[i])
        s.outcome = None
        for k in range(STRIDE):
            if k % (CFG.physics_hz // CFG.control_hz) == 0:
                s.control(command[i, :3], command[i, 3])
            s.integrate()
            if trace is not None:
                trace[i, k] = s.pos
            if s.outcome:
                break
        pose[i, 6:15] = s.R.ravel()
        pose[i, 18:] = s.yaw, s.rate, s.dwell
        ticks[i] = s.tick
        status[i] = OUTCOMES.index(s.outcome or "live")


def render(pos, dirs, solids, engine="auto"):
    n, pixels = dirs.shape[:2]
    if (
        pos.shape != (n, 3)
        or dirs.shape != (n, pixels, 3)
        or solids.shape != (n, 8, 2, 3)
        or n * pixels > 100_000_000
    ):
        raise ValueError("invalid depth batch dimensions")
    end = np.empty((n, pixels))
    hit = np.empty((n, pixels), np.uint8)
    if use_native(engine):
        native().an_depth(n, pixels, pos, dirs, solids, CFG.near, CFG.far, end, hit)
    else:
        for i in range(n):
            end[i], hit[i] = depth(
                SimpleNamespace(size=SIZE, boxes=solids[i]), pos[i], dirs[i], CFG
            )
    return end, hit.view(bool)
