"""NumPy inference for a joint table of default and braking outcomes."""

import numpy as np
from .spec import OUT


def design(x, compact=False):
    """Fold mirror symmetries and retain disagreement and crossing residuals."""
    if x.ndim != 2 or x.shape[1] != 139 or not np.isfinite(x).all():
        raise ValueError("expected 139 finite decision features per row")
    # Indices 73:75 are the relative median. 75:77 are calibrated widths.
    sign = np.where(x[:, 28:30] >= 0, 1.0, -1.0)
    v = x[:, 4:6] * 2.5
    u = x[:, 43:45]
    obs = x[:, 26:28]
    center = x[:, 73:75]
    target = x[:, 34:36]
    lag = x[:, 23:24] * 3
    mismatch = center - target
    geo = [
        x[:, 3:4],
        x[:, 14:16],
        x[:, 20:26],
        x[:, 30:34],
        x[:, 42:43],
        x[:, 75:77],
        x[:, 86:88],
        x[:, 88:96],
        x[:, 106:115],
        x[:, 115:137],
        abs(mismatch),
        abs(center),
        abs(target),
        abs(target - v * lag),
        abs(center - v * lag),
        abs(center - u * lag),
        abs(center - obs),
        abs(u - v),
        np.maximum(abs(target), abs(center)),
        mismatch * sign,
    ]
    if not compact:
        # Exposure stamps are relative to query time. Never use scene IDs or mode.
        seq = x[:, 45:69].reshape(-1, 2, 4, 3)
        dt = np.diff(seq[..., 1], axis=2)
        ok = seq[:, :, 1:, 2] > 0
        slopes = np.where(
            ok, -np.diff(seq[..., 0], axis=2) / np.maximum(0.05, dt), 0.0
        ).clip(-2, 2)
        projections = (center - v * lag) * sign
        geo.extend(
            [
                x[:, 38:40],
                x[:, 69:73],
                x[:, 77:79] * sign,
                x[:, 79:81] * sign,
                x[:, 84:86] * sign,
                x[:, 96:106],
                x[:, 137:139],
                v * sign,
                u * sign,
                obs * sign,
                center * sign,
                x[:, 81:83] * sign,
                projections,
                x[:, 6:8] * sign,
                (slopes * sign[:, :, None]).reshape(len(x), 6),
                np.where(ok, dt, 0.0).reshape(len(x), 6),
                seq[:, :, :, 2].reshape(len(x), 8),
            ]
        )
    return np.column_stack(geo).astype("f")


def softmax(x):
    v = np.exp(x - x.max(axis=-1, keepdims=True))
    return v / v.sum(axis=-1, keepdims=True)


def joint(net, x, cal=True):
    """Rows denote nominal and columns denote brake. Classes success, slow failure, fast failure."""
    z = design(x, bool(net["compact"]))
    z = ((z - net["mean"]) / net["scale"]).clip(-5, 5)
    for j in range(3):
        z = z @ net[f"w{j}"] + net[f"b{j}"][:, None, :]
        if j != 2:
            z = z / (1 + np.exp(-np.clip(z, -35, 35)))
    prob = softmax(z.astype(float)).mean(0)
    if cal:
        prob = softmax(np.log(prob.clip(1e-10)) * net["temp"] + net["offset"])
    return prob.reshape(len(x), 3, 3)


def effects(p):
    nominal, slow = p.sum(2), p.sum(1)
    return nominal[:, 2] - slow[:, 2], slow[:, 0] - nominal[:, 0]


def utility(p, penalty):
    fast, success = effects(p)
    return fast + penalty * success


def heuristic(x):
    # Conservative projected miss, normalized by nominal half sizes after radius.
    return np.max((x[:, 117:119] + 0.5 * x[:, 75:77]) / np.array([0.885, 0.62]), axis=1)


class Model:
    def __init__(self, path=OUT / "locked.npz"):
        with np.load(path, allow_pickle=False) as f:
            self.net = dict(f)
        self.distance = float(self.net["distance"])
        self.cutoff = float(self.net["cutoff"])
        self.penalty = float(self.net["penalty"])
        if (
            not np.isfinite([self.distance, self.cutoff, self.penalty]).all()
            or self.penalty < 0
        ):
            raise ValueError("invalid model")

    def decide(self, x):
        p = joint(self.net, x)
        return utility(p, self.penalty) >= self.cutoff, p
