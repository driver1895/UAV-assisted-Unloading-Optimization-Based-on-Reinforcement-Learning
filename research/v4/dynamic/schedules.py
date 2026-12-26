"""Hand-designed observable schedules. Does not depend on a training framework."""

from dataclasses import dataclass
import numpy as np
from .control import rules
from .env import WAITS
from .passage import later, reserve, progress


@dataclass(frozen=True)
class Rule:
    name: str
    family: str
    a: float = 0
    b: float = 0
    c: float = 0
    d: float = 0
    e: float = 0
    f: float = 0
    g: float = 0

    def choose(self, o):
        if self.family == "original":
            return rules(o, self.name)
        x = progress(o)
        velocity = np.clip(o.vel[:, 0], 1.55, 2.75)
        if self.family == "distance":
            # End points and spacing are policy parameters, not scene metadata.
            # Aim two groups of exposure sites at different phases of the flight.
            done = o.budget - o.left
            first = np.maximum(1, np.rint(o.budget * self.a).astype(int))
            x1 = self.b + (self.c - self.b) * (done - 1) / np.maximum(first - 2, 1)
            x2 = self.d + (self.e - self.d) * (done - first) / np.maximum(
                o.budget - first - 1, 1
            )
            target = np.where(done < first, x1, x2)
            wait = (target - x) / 2.25
        else:
            protected = reserve(o, self.e) & (o.left <= self.d)
            if self.family == "threshold":
                wait = np.where(o.dist > self.a, self.b, self.c)
                wait = np.where((o.count[:, 1] < 2) & (o.dist <= self.a), 0.0, wait)
                wait = np.where(o.dist < self.f, 1.2, wait)
                wait = np.where(o.known, wait, self.g)
            elif self.family == "uncertainty":
                # Seek a better view before the apparent opening leaves the FOV.
                remaining = (o.dist - self.a) / velocity
                uncertain = (o.sigma[:, 1] > self.b) | (o.count[:, 1] < 2)
                wait = np.where(
                    uncertain,
                    np.minimum(remaining * self.c, 0.6),
                    np.minimum(remaining, 0.9),
                )
                wait = np.where(remaining < 0.0, 1.2, wait)
                wait = np.where(o.known, wait, self.g)
            else:
                raise ValueError(self.family)
            wait = np.where(
                protected,
                np.maximum(self.f if self.family == "uncertainty" else self.g, wait),
                wait,
            )
        slot = np.abs(wait[:, None] - WAITS / 200).argmin(1)
        return np.where(o.eligible, slot, -1)


# Frozen development winners for the 8-shot challenge. The progress-only rule
# uses no camera features. Neither receives any geometry from the simulator.
PROGRESS = Rule("distance15", "distance", 0.5, 2.4, 5.7, 8.6, 13.3)
TUNED = Rule("threshold42", "threshold", 3.3, 0.4, 0.2, 3.0, 8.0, 1.8, 0.6)


DELAYED = Rule("delayed", "threshold", 3.3, 0.6, 0.2, 3.0, 8.0, 1.8, 0.6)


@dataclass(frozen=True)
class Coverage:
    """Place remaining shots before a near-field visibility limit.

    The estimate depends only on the current measurement and own velocity.
    Unknown planes revert to the original eight-shot scheduling rule.
    """

    name: str
    limit: float
    service: float
    reserve: int
    measured: bool
    reduce: bool

    def choose(self, o):
        available = o.left - np.where(later(o), 0, self.reserve)
        vx = np.clip(o.vel[:, 0], 1.55, 2.75) if self.measured else 2.25
        duration = np.maximum(0.0, o.dist - self.limit) / vx
        # Stop spending on the first plane when slots are reserved for later.
        count = np.maximum(1, available)
        if self.reduce:
            # One capture now, then only as many as can fit in the window.
            count = np.minimum(count, 1 + np.floor(duration / self.service))
        gap = np.maximum(0.0, (duration - (count - 1) * self.service) / count)
        wait = np.where((o.dist < self.limit) | (available <= 0), 1.2, gap)
        slots = np.abs(wait[:, None] - WAITS / 200).argmin(1)
        fallback = TUNED.choose(o)
        return np.where(o.eligible & o.known, slots, fallback)


def read_development_winners(path):
    """Load the development choices and best pre-existing rule. Never consult a test result."""
    import csv

    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 25 or len({row["name"] for row in rows}) != 25:
        raise ValueError("incomplete fine search")
    out = {}
    for row in rows:
        family = row["family"]
        if family == "coverage":
            if "coverage" not in out:
                flags = {"True": True, "False": False}
                out["coverage"] = Coverage(
                    row["name"],
                    float(row["limit"]),
                    float(row["service"]),
                    int(row["reserve"]),
                    flags[row["measured"]],
                    flags[row["reduce"]],
                )
        else:
            rule = Rule(row["name"], family, *(float(row[k]) for k in "abcdefg"))
            out.setdefault("retuned", rule)
            if rule.name != DELAYED.name:
                out.setdefault("prior_best", rule)
    if len(out) != 3:
        raise ValueError("incomplete schedule families")
    return out
