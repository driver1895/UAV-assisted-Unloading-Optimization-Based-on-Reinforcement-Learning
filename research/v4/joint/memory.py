"""Only public inputs. Four irregular observations for each axis of the tracked plane."""

import numpy as np
from ..dynamic.scene import GOAL


class Track:
    def __init__(self, n):
        self.history = np.zeros((n, 2, 4, 3))
        self.gate = np.zeros(n, int)
        self.stamp = np.full(n, -1.0)

    def observe(self, o):
        k = np.flatnonzero(o.active & o.fresh & o.known)
        if not len(k):
            return k
        reset = k[self.gate[k] != o.gate[k]]
        self.history[reset] = 0
        self.gate[k] = o.gate[k]
        time = o.time[k, None] - o.track_age[k]
        last = self.history[k, :, 0]
        ii, d = np.nonzero(
            o.available[k] & ((last[:, :, 2] == 0) | (time > last[:, :, 1] + 1e-6))
        )
        i = k[ii]
        self.history[i, d, 1:] = self.history[i, d, :-1]
        self.history[i, d, 0, 0] = o.center[i, d] - GOAL[1:][d]
        self.history[i, d, 0, 1] = time[ii, d]
        self.history[i, d, 0, 2] = o.quality[i, d]
        self.stamp[k] = o.time[k]
        return k

    def features(self, o, k):
        a = self.history[k]
        ok = a[:, :, :, 2] > 0
        age = np.where(ok, o.time[k, None, None] - a[:, :, :, 1], 0.0)
        dt = np.diff(age, axis=2)
        valid = ok[:, :, 1:]
        v = np.where(valid, -np.diff(a[:, :, :, 0], axis=2) / np.maximum(0.05, dt), 0)
        values = np.stack((a[:, :, :, 0], age, a[:, :, :, 2] / 2, ok), axis=3)
        return np.column_stack(
            (
                values.reshape(len(k), 32),
                v.reshape(len(k), 6).clip(-3, 3),
                o.velocity[k],
                o.dist[k] / 6,
                o.age[k],
            )
        ).astype("f")


def schedule(o):
    return np.column_stack(
        (
            o.known,
            o.gate >= 2,
            o.left / 8,
            o.dist / 6,
            o.eta / 3,
            o.vel[:, 0] / 2.5,
            o.delay / 0.3,
            o.age,
            o.time / 10,
            o.count[:, 1].clip(0, 3) / 3,
            o.available,
            o.track_age.clip(0, 2),
            o.sigma,
            o.quality / 2,
            o.velocity.clip(-2, 2),
        )
    ).astype("f")
