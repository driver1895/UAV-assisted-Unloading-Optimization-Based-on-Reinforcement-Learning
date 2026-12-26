"""Two slow timing decisions from public state and an already delivered depth image."""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .env import BODY
from .scene import HZ
from .passage import later, progress
from .schedules import DELAYED, TUNED

PAIRS = ("TT", "TD", "DT", "DD")
COLUMNS = (
    "distance",
    "eta",
    "x",
    "speed",
    "up",
    "lateral_speed",
    "time",
    "left",
    "age",
    "z_offset",
    "y_offset",
    "vertical_edges",
    "lateral_edges",
    "height_count",
    "height_age",
    "slope",
    "sigma",
    "target_dz",
    "target_dy",
    "height_gap",
    "first_action",
    "missing",
    "scatter",
    "support",
)
QUALITY = 3


@dataclass(frozen=True)
class Delivered:
    pose: np.ndarray
    end: np.ndarray
    hit: np.ndarray


def delivered(e):
    return Delivered(e.latest_pose, e.latest_end, e.latest_hit)


def context(o, image: Delivered, k, first):
    """A decision is possible only on a recognized distant plane."""
    p = image.pose[k]
    end = image.end[k]
    rotation = p[:, 6:15].reshape(-1, 3, 3)
    unit = BODY @ rotation.transpose(0, 2, 1)
    dx = end * unit[:, :, 0]
    distance = o.dist[k] + o.xyz[k, 0] - p[:, 0]
    same = image.hit[k] & (
        abs(dx - distance[:, None]) <= (0.03 + 0.01 * distance[:, None])
    )
    support = same.sum(1)
    center = (same * dx).sum(1) / np.maximum(1, support)
    scatter = np.sqrt(
        (same * (dx - center[:, None]) ** 2).sum(1) / np.maximum(1, support)
    )
    scatter = np.where(support >= 30, scatter, 0.0)
    y = o.center[k, 0] - o.xyz[k, 1]
    z = o.center[k, 1] - o.xyz[k, 2]
    x = np.column_stack(
        (
            o.dist[k],
            o.eta[k],
            progress(o)[k],
            o.vel[k, 0],
            o.vel[k, 2],
            o.vel[k, 1],
            o.time[k],
            o.left[k],
            o.age[k],
            z,
            y,
            o.quality[k, 1],
            o.quality[k, 0],
            o.count[k, 1],
            o.track_age[k, 1],
            o.slope[k, 1],
            o.sigma[k, 1],
            o.target[k, 1] - o.xyz[k, 2],
            o.target[k, 0] - o.xyz[k, 1],
            abs(z),
            first[k],
            (end == 0).mean(1),
            scatter,
            support,
        )
    )
    if x.shape != (len(k), len(COLUMNS)) or not np.isfinite(x).all():
        raise ValueError("invalid decision context")
    return np.round(x, 6)


class OptionState:
    """Select once per observed segment when the two candidate schedules first differ."""

    def __init__(self, n):
        self.later = np.zeros(n, bool)
        self.action = np.full((n, 2), -1, dtype=np.int8)
        self.tick = np.full((n, 2), -1, dtype=np.int32)
        self.data = np.zeros((n, 2, len(COLUMNS)), np.float64)

    def choose(self, o, image: Optional[Delivered], *, policy=None, fixed=None):
        if (policy is None) == (fixed is None):
            raise ValueError("specify exactly one policy")
        self.later |= o.known & later(o) & o.active
        stage = self.later.astype(int)
        t, d = TUNED.choose(o), DELAYED.choose(o)
        ids = np.arange(len(t))
        needs = (t != d) & (self.action[ids, stage] < 0)
        for j in (0, 1):
            k = np.flatnonzero(needs & (stage == j))
            if not len(k):
                continue
            if image is None:
                raise ValueError("a delivered image is required")
            x = context(o, image, k, self.action[:, 0])
            value = fixed[k, j] if fixed is not None else policy.choose(j, x)
            if not np.isin(value, (0, 1)).all():
                raise ValueError("timing option must choose T or D")
            self.action[k, j] = value
            self.data[k, j] = x
            self.tick[k, j] = np.rint(o.time[k] * HZ).astype(np.int32)
        return np.where(self.action[ids, stage] == 1, d, t)


def design(x, transform):
    """Clip outliers before a low-dimensional nonlinear expansion."""
    z = ((x[:, : len(transform["mu"])] - transform["mu"]) / transform["sd"]).clip(-4, 4)
    if "fourier" in transform:
        phi = np.cos(z @ transform["fourier"] + transform["angle"])
        z = np.column_stack((z, phi))
    elif "left" in transform:
        z = np.column_stack((z, z[:, transform["left"]] * z[:, transform["right"]]))
    return np.column_stack((np.ones(len(x)), z))


class OptionModel:
    """NumPy inference. No feedback from other aircraft or prior flights."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            self.stages = [
                {k[2:]: f[k] for k in f.files if k.startswith(f"{j}_")} for j in (0, 1)
            ]
        for m in self.stages:
            if (
                len(m["mu"]) not in (len(COLUMNS), len(COLUMNS) - QUALITY)
                or not (m["sd"] > 0).all()
            ):
                raise ValueError("unexpected option weights")

    def choose(self, stage, x):
        m = self.stages[stage]
        return (design(x, m) @ m["w"] >= 0).astype(int)


@dataclass(frozen=True)
class QualityRule:
    name: str
    key: str
    level: float
    high: bool

    def choose(self, stage, x):
        return ((x[:, COLUMNS.index(self.key)] >= self.level) == self.high).astype(int)


def load_slow(root, name):
    import csv

    if name in ("full", "partial"):
        return OptionModel(root / f"option_{name}.npz")
    if name == "quality":
        with (root / "option_frozen.csv").open(encoding="utf8", newline="") as f:
            q = next(r for r in csv.DictReader(f) if r["method"] == "quality")
        return QualityRule(
            q["name"],
            q["key"],
            float(q["level"]),
            {"True": True, "False": False}[q["high"]],
        )
    if name in PAIRS:
        return np.array([[int(s == "D") for s in name]], dtype=int)
    raise ValueError(name)
