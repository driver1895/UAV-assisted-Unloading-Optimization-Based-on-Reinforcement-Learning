"""At most one revision per observed gate. A committed image cannot be cancelled."""

from dataclasses import replace
import numpy as np
from ..decision.options import Controller, FEATURES, NUM, context
from ..dynamic.scene import HZ, GOAL
from ..joint.screen import guide
from ..decision.options import fixed
from .samples import team
from .forecast import Online

EXTRA = (
    "drop",
    "new_frame",
    "elapsed",
    "busy",
    "reserved",
    "eligible",
    "service_elapsed",
    "base_slot",
    "base_velocity",
    "prior_s0",
    "prior_s1",
    "prior_s2",
    "prior_v0",
    "prior_v1",
    "prior_v2",
    "update_y",
    "update_z",
    "update_sy",
    "update_sz",
)
PREVIEW = tuple(
    f"{k}_{m}" for m in ("fast", "slow") for k in ("eta", "y", "z", "sy", "sz")
)
NAMES = FEATURES + EXTRA + PREVIEW
SIZE = len(NAMES)
SPEED = np.array([0.0, 2.96, 1.64])


def arrival(dist, vx, command):
    # Invert the integral of a first-order longitudinal response. A heuristic,
    # not the 6-DoF engine; avoid extrapolating past the tracker horizon.
    v = np.maximum(0.4, vx)
    tau = 0.27
    d = np.maximum(0, dist + 0.16)
    t = d / command
    for _ in range(2):
        u = np.exp(-t / tau)
        t = np.maximum(
            0,
            t
            - (command * t + (v - command) * tau * (1 - u) - d)
            / (command + (v - command) * u),
        )
    return np.minimum(t, 2.4)


class Revision:
    def __init__(self, n, choose, kind="gru", initial="team", aligned=True):
        self.choose = choose
        self.base = Controller(n, team() if initial == "team" else fixed())
        self.base.forecast = Online(n, kind)
        self.kind, self.initial, self.aligned = kind, initial, aligned
        self.when = np.full((n, 2), -1, np.int32)
        self.x = np.zeros((n, 2, SIZE), "f")
        self.action = np.full((n, 2), -1, np.int8)
        self.changed = np.zeros(n, np.int16)
        self.motion = np.zeros(n, np.int16)
        self.used = np.zeros((n, 2), bool)

    def trigger(self, o, g):
        t = np.rint(o.time * HZ).astype(int)
        entry = self.base.when[:, g]
        # Capture time, not delivery time. A 20 Hz update between legal ticks is retained.
        newer = (o.time - o.age) * HZ > entry + 0.5
        # A capture on the original decision tick is also new at delivery.
        newer |= (np.abs((o.time - o.age) * HZ - entry) < 0.5) & (o.age > 0)
        drop = o.budget < self.base.x[:, g, 1]
        gate = (
            o.active
            & o.known
            & (o.gate == g + 1)
            & (entry >= 0)
            & (self.when[:, g] < 0)
        )
        return (
            gate & (t % 20 == 0) & (o.dist > 0.55) & (drop | (newer & (o.dist <= 3.75)))
        )

    def features(self, o, g, k, u, slots):
        f = self.base.forecast
        a = self.base.action[k, g]
        h = self.base.x[k, g]
        z = context(o, f, k)
        prior = self.base.when[k, g] / HZ
        extra = [
            h[:, 1] - o.budget[k],
            o.time[k] - o.age[k] >= prior - 1e-6,
            o.time[k] - prior,
            o.busy[k],
            o.reservation[k],
            o.eligible[k],
            o.elapsed[k],
            slots[k],
            u[k, 0],
            np.eye(3)[a // 3],
            np.eye(3)[a % 3],
        ]
        idx = [FEATURES.index(w) for w in ("mean_y", "mean_z", "scale_y", "scale_z")]
        extra.append(z[:, idx] - h[:, idx])
        for cmd in SPEED[1:]:
            eta = arrival(o.dist[k], o.vel[k, 0], cmd)
            b = f.at(o.time[k] + eta, k)
            extra.extend((eta, b[..., 0], b[..., 1]))
        x = np.column_stack([z, *extra]).astype("f")
        if x.shape != (len(k), SIZE) or not np.isfinite(x).all():
            raise ValueError("invalid revision observation")
        return x

    def step(self, o):
        u, slots = self.base.step(o)
        for g in (0, 1):
            k = np.flatnonzero(self.trigger(o, g))
            if len(k):
                x = self.features(o, g, k, u, slots)
                a = np.asarray(self.choose(g, x, k))
                if (
                    a.shape != (len(k),)
                    or a.dtype.kind not in "iu"
                    or np.any((a < 0) | (a >= NUM))
                ):
                    raise ValueError("invalid revision")
                self.when[k, g] = np.rint(o.time[k] * HZ).astype(int)
                self.x[k, g] = x
                self.action[k, g] = a
        row = np.arange(len(u))
        g = (o.gate - 1).clip(0, 1)
        held = np.maximum(0, self.action[row, g])
        active = o.known & o.active & np.isin(o.gate, (1, 2))
        # Change only the next uncommitted request. Respect even the last outstanding slot.
        k = np.flatnonzero(
            active & o.eligible & (o.dist > 0.55) & ~self.used[row, g] & (held >= 3)
        )
        if len(k):
            decision = np.where(held[k] // 3 == 1, 0, 5)
            self.changed[k] += decision != slots[k]
            slots[k] = decision
            self.used[k, g[k]] = True
        k = np.flatnonzero(active & (o.dist > -0.60) & (held % 3 != 0))
        if len(k):
            cmd = np.minimum(
                SPEED[held[k] % 3], np.maximum(0.0, 1.7 * (GOAL[0] - o.xyz[k, 0]))
            )
            self.motion[k] += u[k, 0] != cmd
            if self.aligned:
                eta = o.eta.copy()
                eta[k] = arrival(o.dist[k], o.vel[k, 0], np.maximum(0.4, cmd))
                view = self.base.forecast.view(replace(o, eta=eta), "mean")[0]
                u[k, 1:] = guide(view)[k, 1:]
            u[k, 0] = cmd
        return u, slots
