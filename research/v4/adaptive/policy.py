"""Only this module runs at decision time. Inputs: pre-shot state and past telemetry."""

from dataclasses import dataclass
import numpy as np
from ..dynamic.scene import HZ
from ..timing.control import geometry
from ..timing.latency.critic import parameters, proposals

MS = np.array([0, 200, 400])
TICKS = MS * HZ // 1000
PERSISTENCE = np.array([0.0, 0.45, 0.75, 0.93, 0.985])
LEARNED = ("uniform", "latest", "ema", "mixture", "known")
GEO = ("blind", "static", "mean_geo", "mixture_geo", "known_geo")
ARMS = LEARNED + GEO
PRIVILEGED = ("known", "known_geo")


@dataclass(frozen=True)
class Receipt:
    """Valid estimate ready, first actuator use, and end tick. Missing stamps are -1."""

    ready: np.ndarray
    consumed: np.ndarray
    end: np.ndarray

    def evidence(self):
        ready, used, end = [
            np.asarray(x) for x in (self.ready, self.consumed, self.end)
        ]
        if (
            ready.ndim != 1
            or ready.shape != used.shape
            or ready.shape != end.shape
            or any(x.dtype.kind != "i" for x in (ready, used, end))
        ):
            raise ValueError("unaligned telemetry")
        seen = ready >= 0
        exact = used >= 0
        if (
            np.any(ready < -1)
            or np.any(used < -1)
            or np.any(end <= 0)
            or np.any(ready >= end)
            or np.any(exact & (~seen | (used >= end) | (used < ready)))
        ):
            raise ValueError("impossible stamps")
        # At the terminal tick the controller cannot issue another command.
        possible = np.where(
            exact[:, None],
            (used - ready)[:, None] == TICKS,
            ~seen[:, None] | ((end - ready)[:, None] <= TICKS),
        )
        if not possible.any(1).all():
            raise ValueError("timestamp outside the disclosed lag support")
        return possible, exact


class History:
    """Posterior over constant persistence and current lag, one independent state per lane."""

    def __init__(self, n):
        self.n = n
        self.mass = np.full((n, len(PERSISTENCE), 3), 1 / (len(PERSISTENCE) * 3))
        self.last = np.full((n, 3), 1 / 3)
        self.ema = self.last.copy()

    def predict(self, arm):
        if arm in ("mixture", "mixture_geo"):
            return self.mass.sum(1)
        if arm == "latest":
            return self.last.copy()
        if arm == "ema":
            return self.ema.copy()
        if arm in ("uniform", "mean_geo", "blind", "static"):
            return np.full((self.n, 3), 1 / 3)
        raise ValueError("privileged or invalid predictor")

    def observe(self, receipt):
        possible, exact = receipt.evidence()
        if len(exact) != self.n:
            raise ValueError("lane count changed")
        self.last[exact] = possible[exact]
        self.ema[exact] = 0.5 * (self.ema[exact] + possible[exact])
        q = self.mass * possible[:, None, :]
        q /= q.sum((1, 2), keepdims=True)
        sticky = PERSISTENCE[None, :, None]
        self.mass = sticky * q + (1 - sticky) * q.sum(-1, keepdims=True) / 3


def scores(x, seed):
    """Re-evaluate the frozen 4.9G critic under every possible lag, before the choice."""
    d = parameters("shared", seed)
    z = np.stack([proposals(x, int(ms), "shared") for ms in MS], 1)
    t = ((z - d["mu"]) / d["sd"]).clip(-5, 5)
    for k in (0, 2, 4):
        t = (
            np.einsum("...i,ji->...j", t, d[f"model.{k}.weight"], optimize=False)
            + d[f"model.{k}.bias"]
        )
        if k < 4:
            t = t / (1 + np.exp(-t))
    if not np.isfinite(t).all():
        raise ArithmeticError("nonfinite expected utility")
    return t[..., 0]


def choose(arm, x, p, cfg, seed=0, values=None):
    if (
        p.shape != (len(x), 3)
        or (p < 0).any()
        or not np.allclose(p.sum(1), 1, rtol=0, atol=1e-10)
    ):
        raise ValueError("invalid forecast")
    if arm in LEARNED:
        v = scores(x, seed) if values is None else values
        if v.shape != (len(x), 3, 6) or not np.isfinite(v).all():
            raise ValueError("invalid proposal scores")
        return np.einsum("ij,ijk->ik", p, v, optimize=False).argmax(1)
    if arm == "blind":
        return geometry(x, *cfg["blind"])
    if arm == "static":
        return geometry(x, *cfg["static"])
    if arm not in GEO:
        raise ValueError("invalid policy")
    site, margin = cfg["dynamic"]
    return geometry(x, site, margin + (p @ MS)[:, None] / 1000)
