"""Deterministic policy improvement from predicted paired terminal changes, deployment only."""

import json
import numpy as np
from ..approach.encoding import predict
from ..intervention.model import softmax
from .gate_io import GatePolicy, GROOT, design, verify_gate
from .gates import COUNT, geometry, fixed
from .spec import ROOT, sha

QROOT = ROOT / "improvement"
COEF = (0.0, 0.025, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.60, 0.80, 1.0, 1.5)
MIX = tuple(j / 20 for j in range(21))
RISK_SCALE = 4.0


def verify():
    verify_gate()
    cfg = json.loads((QROOT / "locked.json").read_text(encoding="utf8"))
    if cfg["gate"] != sha(GROOT / "locked.json"):
        raise RuntimeError("new continuation policy")
    if set(cfg["files"]) != {"paired.npz", "screen.csv", "loss.csv"}:
        raise ValueError("incomplete improvement lock")
    for name, expected in cfg["files"].items():
        if sha(QROOT / name) != expected:
            raise RuntimeError("policy changed after lock")
    return cfg


def effect(net, x):
    """A positive first output favours success. A positive second one increases cost."""
    z = predict(net, x, True).astype(float)
    z = z.reshape(len(z), len(x), COUNT - 1, 7)
    out = softmax(z[..., 0:3]).mean(0)
    gain = out[..., 1] - out[..., 2]
    delta = z[..., 6].mean(0) / RISK_SCALE
    return tuple(np.column_stack((np.zeros(len(x)), v)) for v in (gain, delta))


class Improvement:
    def __init__(self, name):
        cfg = verify()
        self.name = name
        if name == "M":
            self.lam = cfg["M"]
            self.u = GatePolicy("U")
            self.k = GatePolicy("K")
        elif name in ("Q", "Q0"):
            self.lam = cfg["Q"] if name == "Q" else 0.0
            with np.load(QROOT / "paired.npz", allow_pickle=False) as f:
                self.net = dict(f)
            if not all(np.isfinite(v).all() for v in self.net.values()):
                raise ValueError("nonfinite export")
        else:
            raise ValueError(name)

    def __call__(self, x, gate):
        if self.name == "M":
            u = self.u.forecast(x, gate)[0]
            k = self.k.forecast(x, gate)[0]
            return ((1 - self.lam) * u + self.lam * k).argmax(1)
        gain, delta = effect(self.net, design(x, gate))
        return (gain - self.lam * delta).argmax(1)


def controller(name):
    if name in ("A", "B"):
        a = 2 if name == "A" else 1
        return fixed(a, a)
    if name == "G":
        return geometry
    if name in ("U", "K"):
        return GatePolicy(name)
    return Improvement(name)
