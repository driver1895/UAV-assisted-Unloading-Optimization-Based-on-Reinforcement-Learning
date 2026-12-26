"""Optional deterministic CPU service fields at physics-tick resolution."""

import numpy as np
from .env import Fleet

MODES = ("exact", "defer", "late", "tiny", "wide", "event")


def set_service(cs, service, mode):
    """Overlay a shared pre-sampled load on a fresh episode batch."""
    if mode not in (*MODES, "blocks") or any(c.delay != 200 or c.jitter for c in cs):
        raise ValueError("service profiles require nominal 200 ms without other jitter")
    for c, tape in zip(cs, service):
        rng = np.random.default_rng([437, c.seed])
        if mode == "late":
            tape[:] = 41
        if mode == "tiny":
            tape[:] = rng.choice([39, 41], size=len(tape))
        if mode in ("wide", "event"):
            tape[:] = rng.integers(25, 56, len(tape))
        if mode == "blocks":
            rng = np.random.default_rng([438, c.seed])
            offset = rng.integers(0, 20)
            group = (np.arange(len(tape)) + offset) // 20
            tape[:] = rng.integers(25, 56, int(group[-1]) + 1)[group]


class ClockFleet(Fleet):
    """Only the simulated server sees the realization. All pilots see 200 ms nominal."""

    def __init__(self, cs, mode, engine, spatial):
        super().__init__(cs, engine, spatial)
        self.mode = mode
        set_service(cs, self.service, mode)

    def decision_tick(self):
        if self.mode == "event":
            return np.ones(self.n, bool)
        tick = super().decision_tick()
        if self.mode == "defer":
            return tick & (self.last_due < self.ticks)
        return tick

    def _fresh_batch(self, cases):
        return ClockFleet(cases, self.mode, self.engine, self.voxels is not None)
