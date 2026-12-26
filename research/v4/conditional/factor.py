"""Paired probabilities without observing the reference outcome at prediction time."""

import json
import numpy as np
from ..approach.encoding import predict, sigmoid, logit
from .gate_io import design, GROOT, verify_gate
from .spec import ROOT, sha

FROOT = ROOT / "probability"


def verify():
    verify_gate()
    cfg = json.loads((FROOT / "locked.json").read_text(encoding="utf8"))
    if cfg["gate"] != sha(GROOT / "locked.json") or set(cfg["files"]) != {
        "D.npz",
        "F.npz",
        "loss.csv",
    }:
        raise RuntimeError("mismatched probability archive")
    for name, digest in cfg["files"].items():
        if sha(FROOT / name) != digest:
            raise ValueError("changed probability checkpoint")
    return cfg


def joint(prob, paired):
    """Output local collision rates and flip law (unchanged, rescued, harmed)."""
    base = prob[:, :1]
    if paired:
        rescued = base * prob[:, 1:7]
        harmed = (1 - base) * prob[:, 7:]
        risk = np.column_stack((base, base - rescued + harmed))
    else:
        risk = prob
        rescued = base * (1 - risk[:, 1:])
        harmed = (1 - base) * risk[:, 1:]
    flip = np.stack((1 - rescued - harmed, rescued, harmed), -1)
    if (
        not np.isfinite(flip).all()
        or flip.shape[1:] != (6, 3)
        or not (flip >= -1.0e-10).all()
        or not np.allclose(flip.sum(-1), 1)
    ):
        raise ValueError("invalid action distribution")
    return risk, flip


def raw(net, z):
    return sigmoid(predict(net, z, True).astype(float)).mean(0)


class Forecaster:
    def __init__(self, name):
        verify()
        if name not in ("D", "F"):
            raise ValueError(name)
        self.paired = name == "F"
        with np.load(FROOT / (name + ".npz"), allow_pickle=False) as f:
            self.net = dict(f)

    def __call__(self, x, gate):
        z = design(x, gate)
        out = raw(self.net, z)
        par = self.net["cal"][gate]
        return joint(sigmoid(logit(out) * par[:, 0] + par[:, 1]), self.paired)
