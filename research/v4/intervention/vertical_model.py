"""Directional corrections and decision scores, NumPy only."""

import numpy as np
from .spec import OUT
from .model import softmax


def residual(x, slower):
    # 116 and 126 contain projected z errors mirrored with observed z motion.
    sign = np.where(x[:, 29] < 0, -1.0, 1.0)
    return np.where(slower, x[:, 126], x[:, 116]) * sign


def geometric(x, slower, cutoff, only):
    err = residual(x, slower)
    take = (abs(err) > cutoff) & (slower | ~np.bool_(only))
    return np.where(take, np.sign(err), 0).astype(int)


def directional(x, slower, direction, full):
    if x.ndim != 2 or x.shape[1] != 139 or not np.isfinite(x).all():
        raise ValueError("invalid approach state")
    # Express all signed vertical quantities in the proposed action's direction.
    u = x[:, 44]
    v = x[:, 5] * 2.5
    vz = x[:, 29]
    slope = x[:, 37]
    z = x[:, 74]
    target = x[:, 35]
    eta = x[:, 23] * 3 + slower * x[:, 83]
    err = residual(x, slower)
    order = np.where(vz < 0, -1.0, 1.0)
    median = z + slower * x[:, 80]
    # The reference command can change after this single decision.
    dwell = eta + 0.14
    predicted = v * 0.18 * (1 - np.exp(-dwell / 0.18)) + u * (
        dwell - 0.18 * (1 - np.exp(-dwell / 0.18))
    )
    late = median + 0.14 * slope - predicted
    gap = np.clip(u + direction * 0.8, -1.75, 1.75) - u
    shift = gap * (eta - 0.18 * (1 - np.exp(-eta / 0.18)))
    signed = (
        np.column_stack(
            [
                err,
                late,
                z,
                target,
                x[:, 27],
                v,
                u,
                u - v,
                vz,
                slope,
                x[:, 41],
                x[:, 80],
                x[:, 82],
                x[:, 2],
                x[:, 85],
                x[:, 78],
                z - target,
                z - x[:, 41],
                target - x[:, 41],
                z - x[:, 27],
                x[:, 27] - v * eta,
                median - u * eta,
                median - v * eta,
                slope - vz,
                order,
                shift,
            ]
        )
        * direction[:, None]
    )
    scalar = np.column_stack(
        [
            slower,
            direction,
            eta,
            x[:, 14:16],
            x[:, 21],
            x[:, 25],
            x[:, 31],
            x[:, 33],
            x[:, 39],
            x[:, 76],
            x[:, 87],
            x[:, 112:115],
            abs(err),
            abs(late),
            abs(z),
            abs(target),
            abs(v),
            abs(u),
            abs(vz),
            abs(slope),
            abs(z - target),
            abs(u - v),
            abs(err - shift) - abs(err),
            abs(late - shift) - abs(late),
            x[:, 75],
            x[:, 117],
            x[:, 127],
            x[:, 3],
            x[:, 42],
        ]
    )
    parts = [signed, scalar]
    if full:
        hist = x[:, 57:69].reshape(-1, 4, 3).copy()
        hist[:, :, 0] *= direction[:, None]
        dt = np.diff(hist[:, :, 1], axis=1)
        rate = np.where(
            hist[:, 1:, 2] > 0,
            -np.diff(hist[:, :, 0], axis=1) / np.maximum(dt, 0.05),
            0.0,
        ).clip(-2, 2)
        parts.extend(
            [
                hist.reshape(len(x), 12),
                rate,
                x[:, 69:73],
                x[:, 88:106],
                x[:, 119:125],
                x[:, 129:137],
            ]
        )
    return np.column_stack(parts).astype("f")


def inputs(x, slower, full):
    return np.stack(
        [directional(x, slower, np.full(len(x), sign), full) for sign in (-1, 1)],
        axis=1,
    )


def proba(net, x, slower, calibrated=True):
    v = inputs(x, slower, bool(net["full"]))
    z = ((v.reshape(-1, v.shape[-1]) - net["mean"]) / net["sd"]).clip(-5, 5)
    for j in range(3):
        z = z @ net[f"w{j}"] + net[f"b{j}"][:, None, :]
        if j != 2:
            z = z / (1 + np.exp(-np.clip(z, -35, 35)))
    p = softmax(z.astype(float).reshape(len(z), len(x), 2, 2, 3)).mean(0)
    if calibrated:
        logp = np.log(p.clip(1e-10))
        p = softmax(logp * net["temperature"] + net["bias"])
    return p


def advantage(p, penalty):
    # Outcomes are unchanged, beneficial flip or harmful flip.
    delta = p[..., 1] - p[..., 2]
    return delta[:, :, 0] + penalty * delta[:, :, 1]


def choose(p, slower, cutoff, penalty, only):
    score = advantage(p, penalty)
    action = np.where(score[:, 0] > score[:, 1], -1, 1)
    active = (score.max(1) > cutoff) & (slower | ~np.bool_(only))
    return np.where(active, action, 0)


class Adjustment:
    def __init__(self, path=OUT / "adjustment.npz"):
        with np.load(path, allow_pickle=False) as f:
            self.net = dict(f)

    def decide(self, x, slower):
        n = self.net
        return choose(
            proba(n, x, slower),
            slower,
            float(n["cutoff"]),
            float(n["penalty"]),
            bool(n["only"]),
        )

    def rule(self, x, slower):
        return geometric(
            x, slower, float(self.net["geom_cutoff"]), bool(self.net["geom_only"])
        )
