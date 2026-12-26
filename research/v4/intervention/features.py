"""On-board decision inputs. No future samples or simulation state."""

from functools import lru_cache
import numpy as np
from ..dynamic.inputs import features
from ..dynamic.scene import GOAL
from ..dynamic.passage import later
from ..risk.safe import OUT as PRIOR, strata
from ..risk.belief import Predictor
from ..risk.world import ROOT


@lru_cache(None)
def models():
    with np.load(PRIOR / "scale.npz", allow_pickle=False) as f:
        return Predictor(ROOT / "belief.npz"), f["edges"], f["scale"]


def ready(o, d):
    return (
        o.active
        & o.known
        & later(o)
        & (o.dist > 0)
        & (o.dist <= d)
    )


def brake(cmd, active):
    a = cmd.copy()
    a[active, 0] = np.clip(cmd[active, 0] * 0.74, 0.85, 2.75)
    return a


def vector(o, mem, k, cmd):
    """State and candidate flight projections at nominal and delayed passage."""
    predictor, edges, scale = models()
    x = mem.encode(o, k, o.eta[k])
    b = predictor.predict(x, o.target[k])
    v = o.vel[k]
    xyz = o.xyz[k, 1:]
    u = cmd[k]
    eta = o.eta[k]
    idx = strata(x[:, 4:6], edges)
    width = b.width * scale[1 + idx]
    # Approximate the velocity servo by an exponential response. Closed-loop labels
    # always come from the full rigid body backend, never from this extrapolation.
    lag = 0.22
    delay = 0.26 * np.maximum(eta - lag * (1 - np.exp(-eta / lag)), 0.0)
    extra = predictor.predict(mem.encode(o, k, eta + delay), o.target[k])
    raw = features(o)[k]
    seq = x[:, 18:42].reshape(len(k), 2, 4, 3).astype(float)
    dt = np.diff(seq[:, :, :, 1], axis=2)
    valid = seq[:, :, 1:, 2] > 0
    slopes = np.where(
        valid, -np.diff(seq[:, :, :, 0], axis=2) / np.maximum(dt, 0.05), 0.0
    ).clip(-2.0, 2.0)
    change = np.where(valid[:, :, 1], slopes[:, :, 0] - slopes[:, :, 1], 0.0)
    duration = np.where(valid, dt, 0.0).sum(2)
    available = o.available[k]
    # Relative errors are reflected with their corresponding motion direction.
    sign = np.where(o.velocity[k] < 0, -1.0, 1.0)
    blocks = [
        raw,
        u,
        x[:, 18:46],
        b.center - xyz,
        width,
        (b.upper - b.center) - (b.center - b.lower),
        extra.center - b.center,
        o.center[k] - GOAL[1:],
        delay,
        change,
        duration,
        np.abs(v[:, 1:]),
        np.abs(u[:, 1:]),
        np.abs(o.velocity[k]),
        np.abs(o.slope[k]),
        np.abs(change),
        np.abs(o.target[k] - b.center),
        np.abs(o.linear[k] - b.center),
        np.abs(b.center - GOAL[1:]),
        np.abs(o.center[k] - GOAL[1:]),
        o.velocity[k] * (o.center[k] - GOAL[1:]),
        o.velocity[k] * o.slope[k],
        o.slope[k] * sign,
        np.linalg.norm(v, axis=1),
        np.linalg.norm(u, axis=1),
        np.linalg.norm((v - u) / 0.18, axis=1),
    ]
    projected = []
    for t, center in ((eta, b.center), (eta + delay, extra.center)):
        h = t[:, None]
        travel = u[:, 1:] * h + (v[:, 1:] - u[:, 1:]) * lag * (1 - np.exp(-h / lag))
        delta = center - (xyz + travel)
        projected.append(delta)
        blocks.extend(
            [
                delta * sign,
                abs(delta),
                abs(delta) + width * 0.5,
                abs(delta + o.slope[k] * 0.15),
                abs(delta - o.slope[k] * 0.15),
            ]
        )
    blocks.extend(
        [
            abs(projected[1]) - abs(projected[0]),
            np.where(available, b.center - o.center[k], 0.0) * sign,
        ]
    )
    out = np.column_stack(blocks).astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError("invalid observation")
    return out
