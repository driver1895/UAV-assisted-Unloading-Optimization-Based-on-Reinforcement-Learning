"""NumPy-only first-contact law at the instant a command is committed."""

from dataclasses import dataclass
import numpy as np
from ..approach.encoding import predict, logit, sigmoid
from ..intervention.model import softmax
from .forecast import design, travel
from .spec import ROOT, MODELS


@dataclass(frozen=True)
class Law:
    times: np.ndarray
    mass: np.ndarray

    @property
    def cumulative(self):
        return np.cumsum(self.mass[:, :-1], axis=1)

    @property
    def risk(self):
        return self.cumulative[:, -1]

    @property
    def inside(self):
        return self.mass[:, 1:-1].sum(1)

    @property
    def hazard(self):
        """Risk within each bin conditional on surviving the earlier bins."""
        prior = np.column_stack((np.zeros(len(self.mass)), self.cumulative[:, :-1]))
        return np.divide(
            self.mass[:, :-1], 1 - prior, out=np.zeros_like(prior), where=prior < 1
        ).clip(0, 1)

    def at(self, seconds):
        """CDF bounds from depth binning alone, given the estimated servo timeline.

        The front is an atom. Within a quarter the collision may occur anywhere.
        These are not statistical uncertainty bounds on the actual contact time.
        """
        horizon = np.broadcast_to(np.asarray(seconds, float), (len(self.mass),))
        if not np.isfinite(horizon).all() or (horizon < 0).any():
            raise ValueError("expected a nonnegative finite horizon")
        t = horizon[:, None]
        low = (self.mass[:, :-1] * (self.times <= t)).sum(1)
        high = low + (
            self.mass[:, 1:5] * ((self.times[:, :-1] < t) & (t < self.times[:, 1:]))
        ).sum(1)
        return low, high


def raw(net, z):
    logits = predict(net, z, True).astype(float)
    if logits.shape[-1] == 1:
        risk = sigmoid(logits[:, :, 0]).mean(0)
        share = np.broadcast_to(net["share"], (len(risk), 5))
    else:
        probability = softmax(logits).mean(0)
        risk = probability[:, :5].sum(1)
        share = probability[:, :5] / risk[:, None].clip(1e-20)
    return risk, share


def calibrated(net, z):
    p, share = raw(net, z)
    temp, offset = net["platt"]
    q = sigmoid(logit(p) * temp + offset)
    mass = np.column_stack([share * q[:, None], 1 - q])
    if (
        not np.isfinite(mass).all()
        or (mass < 0).any()
        or not np.allclose(mass.sum(1), 1, atol=1e-7, rtol=0)
    ):
        raise ValueError("invalid first-contact law")
    return mass


class WindowRisk:
    """No actual future time, frame dimensions, world identifiers or outcome inputs."""

    kinds = MODELS
    multi = ("window", "direct")

    def __init__(self, kind="window", root=ROOT):
        if kind not in self.kinds:
            raise ValueError(kind)
        with np.load(root / (kind + ".npz"), allow_pickle=False) as z:
            self.net = dict(z)
        self.window = kind in self.multi
        if (
            not np.all(self.net["sd"] > 0)
            or any(not np.isfinite(v).all() for v in self.net.values())
            or self.net["platt"].shape != (2,)
            or self.net["platt"][0] <= 0
        ):
            raise ValueError("invalid forecast weights")

    def __call__(self, x):
        z = design(x, self.window)
        return Law(travel(x), calibrated(self.net, z))


class RiskMonitor:
    """Read-only shadow predictions at the two controller decision events.

    A missing event remains NaN, never zero risk. Use a fresh instance per batch.
    The callback never receives the simulator, true gate IDs or future labels.
    """

    def __init__(self, size, predictor=None):
        self.predictor = WindowRisk() if predictor is None else predictor
        self.mass = np.full((size, 2, 6), np.nan)
        self.times = np.full((size, 2, 5), np.nan)

    @property
    def seen(self):
        return np.isfinite(self.mass[..., -1])

    def __call__(self, k, slot, x):
        k = np.asarray(k)
        if (
            k.ndim != 1
            or k.dtype.kind not in "ui"
            or len(k) != len(x)
            or len(np.unique(k)) != len(k)
            or (k < 0).any()
            or (k >= len(self.mass)).any()
            or slot not in (0, 1)
            or self.seen[k, slot].any()
        ):
            raise ValueError("invalid or repeated risk event")
        prediction = self.predictor(x)
        self.times[k, slot] = prediction.times
        self.mass[k, slot] = prediction.mass
        return prediction
