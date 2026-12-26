"""Executable public-state control and sequential monitoring, isolated from the simulator."""

from dataclasses import dataclass
import json
import numpy as np
import torch
from ..conditional.gates import GateLayer, fixed
from ..conditional.pilot import physical
from ..dynamic.inputs import commitment
from ..dynamic.scene import HZ
from .policy import Actor
from .flight import load, Monitor
from .reserve import project
from .risk import predict
from .drift import Evidence, WEIGHT
from .online import Filter, BATCH
from .forget import Detector, LOCK


@dataclass(frozen=True)
class Reading:
    gate: int
    static: float
    filtered: float
    attenuation: float
    probability: float


class Controller:
    """One instance per flight or batch. Input: a delivered observation and its public image."""

    def __init__(self, seed, n=1, search=True):
        self.actor = Actor(seed, load(seed, "J"), n)
        self.method = "Search" if search else "J"
        self.layer = GateLayer(n, fixed(0, 0))
        self.monitor = Monitor(n, self.layer)
        self.changed = np.zeros(n, int)

    @torch.no_grad()
    def step(self, o, image):
        cmd, slots, record = self.actor.step(o)
        new = project(o, slots, self.method)
        k = slots != new
        if k.any():
            # The current appointment is part of the conditional continuous policy.
            ctx = record[0]
            rem = torch.from_numpy(commitment(o, new))
            mu = self.actor.heads.mean(ctx, rem)
            adjusted = physical(self.actor.forecast.view(o, "window")[0], mu.numpy())
            cmd[k] = adjusted[k]
            self.changed += k
        self.layer.step(o, image, cmd)
        self.monitor.record(o, self.actor.forecast)
        rows, gates = np.nonzero(
            self.layer.tick == np.rint(HZ * o.time).astype(int)[:, None]
        )
        return cmd, new, rows, gates


class RiskSession:
    """Persistent state for a fixed controller. Feedback is accepted only after a flight."""

    def __init__(self):
        cfg = json.loads(LOCK.read_text(encoding="utf8"))
        self.detector = Detector(np.asarray(cfg["transform"]), cfg["threshold"])
        self.evidence = Evidence(
            torch.load(WEIGHT, map_location="cpu", weights_only=True)
        )
        self.model = Filter()
        self.pending = []
        self.current = {}
        self.w = None

    def observe(self, g, x, aux):
        """Return a probability only for a delivered, identified gate entry."""
        p = predict(x[None], aux[None], np.array([g]))["static"][0]
        q = self.evidence(x[None], np.ones(1, bool))[0] if g == 0 else None
        return self.issue(g, p, q)

    def issue(self, g, p, q=None):
        if g not in (0, 1) or g in self.current or (g == 0 and self.current):
            raise ValueError("one commitment per gate, in order")
        if not np.isfinite(p) or p < 0 or p > 1:
            raise ValueError("invalid probability")
        if g == 1 and q is not None:
            raise ValueError("gate two cannot advance the detector")
        if self.w is None:
            self.w = self.detector.enter(
                np.asarray(q) if g == 0 else np.full(4, 0.25), p if g == 0 else 0.5
            )
        posterior = float(self.model.predict(np.array([float(p)]), np.array([g]))[0])
        self.current[g] = float(p)
        return Reading(
            g, float(p), posterior, self.w, posterior + self.w * (p - posterior)
        )

    def finish(self, feedback):
        """Binary failure for each issued score, or -1 when no score/outcome is available."""
        y = np.asarray(feedback)
        if (
            y.shape != (2,)
            or not np.isin(y, (-1, 0, 1)).all()
            or any(g not in self.current and y[g] >= 0 for g in range(2))
        ):
            raise ValueError("no feedback for unobserved gates")
        if self.w is None:
            self.detector.enter(np.full(4, 0.25), 0.5)
        self.pending.append(([self.current.get(g, 0.5) for g in range(2)], y.copy()))
        self.current = {}
        self.w = None
        if len(self.pending) == BATCH:
            values, labels = map(np.asarray, zip(*self.pending))
            picked = labels >= 0
            self.model.finish(values[picked], np.nonzero(picked)[1], labels[picked])
            self.pending.clear()

    def finish_position(self, controller, end_x):
        if len(controller.layer.tick) != 1:
            raise ValueError("single-flight interface required")
        fired = controller.layer.tick[0] >= 0
        if set(np.flatnonzero(fired)) != set(self.current) or not np.isfinite(end_x):
            raise ValueError("missing observation or endpoint")
        self.finish(np.where(fired, end_x < controller.layer.plane[0] + 0.69, -1))
