"""Three previous camera receipts. Every field is available at receipt time."""

import numpy as np

from ..dynamic.scene import GOAL

DEPTH = 3
FIELDS = (
    "age",
    "service",
    "y",
    "z",
    "vx",
    "vy",
    "vz",
    "gate",
    "fresh_y",
    "fresh_z",
    "center_y",
    "center_z",
    "quality_y",
    "quality_z",
)


class Receipts:
    def __init__(self, n):
        self.buffer = np.zeros((n, DEPTH + 1, len(FIELDS)))
        self.count = np.zeros(n, int)

    def observe(self, obs):
        k = np.flatnonzero(obs.active & obs.fresh)
        if not len(k):
            return
        seen = obs.available[k] & (np.abs(obs.track_age[k] - obs.age[k, None]) < 1e-6)
        self.buffer[k, 1:] = self.buffer[k, :-1]
        self.buffer[k, 0] = np.column_stack(
            (
                obs.time[k] - obs.age[k],
                obs.age[k],
                obs.xyz[k, 1:] - GOAL[1:],
                obs.vel[k],
                np.where(obs.known[k], obs.gate[k], 0),
                seen,
                (obs.center[k] - GOAL[1:]) * seen,
                obs.quality[k] * seen,
            )
        )
        self.count[k] += 1

    def previous(self, obs, k):
        # Exclude the latest receipt even if the decision follows it by one tick.
        past = self.buffer[k, 1:].copy()
        valid = past[:, :, 1] > 0
        past[:, :, 0] = np.where(valid, obs.time[k, None] - past[:, :, 0], 0.0)
        if np.any(valid & (past[:, :, 0] <= past[:, :, 1])):
            raise ValueError("receipt arrived at or after the decision")
        return past.astype("f")
