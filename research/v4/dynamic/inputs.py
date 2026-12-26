"""Numpy-only interface shared by the learning and ONNX policies."""

import numpy as np
from .scene import GOAL
from .env import WAITS

H = 64
OFFSET = np.array([1.8, 0.0], np.float32)
SCALE = np.array([0.95, 1.75], np.float32)
WAIT_S = WAITS / 200
DIM = 42


def features(o):
    """Explicit whitelist. No actual next service time, gate phase or family."""
    rel = GOAL - o.xyz
    result = np.column_stack(
        (
            rel[:, 0] / 18,
            rel[:, 1:],
            o.vel / 2.5,
            o.tilt * 3,
            o.time / 15,
            np.minimum(o.left, 16) / 12,
            np.minimum(o.budget, 16) / 12,
            (o.left / np.maximum(o.budget, 1)),
            o.delay / 0.3,
            np.clip(o.age, -1, 2) / 2,
            o.busy,
            o.elapsed / 0.3,
            o.reservation,
            o.eligible,
            o.fresh,
            o.known,
            o.available,
            o.dist / 6,
            np.minimum(o.eta, 3) / 3,
            np.minimum(o.track_age, 2) / 2,
            o.center - o.xyz[:, 1:],
            o.velocity,
            o.quality / 2,
            np.minimum(o.count, 4) / 4,
            o.target - o.xyz[:, 1:],
            o.slope,
            o.sigma,
            o.linear - o.xyz[:, 1:],
        )
    ).astype(np.float32)
    if result.shape[1] != DIM:
        raise RuntimeError(f"expected {DIM} features, got {result.shape}")
    return result


def commitment(o, slots):
    return np.where(slots >= 0, WAIT_S[slots], o.reservation).astype(np.float32)
