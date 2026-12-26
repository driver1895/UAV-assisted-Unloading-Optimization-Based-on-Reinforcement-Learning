"""Counterfactual first-gate action values. Online methods use only NumPy."""

import numpy as np
from ..intervention.model import softmax, heuristic
from ..intervention.vertical_model import residual
from .encoding import canonical, align, predict
from .runtime import encode
from .spec import ROOT


def raw_tables(net, x):
    logits = predict(net, canonical(x, bool(net["history"])), True).astype(float)
    out = softmax(logits[:, :, :30].reshape(len(logits), len(x), 6, 5)).mean(0)
    flip = softmax(logits[:, :, 30:].reshape(len(logits), len(x), 5, 2, 3)).mean(0)
    return out, flip


def tables(net, x):
    out, flip = raw_tables(net, x)
    a = softmax(np.log(out.clip(1e-10)) * net["t_out"] + net["b_out"])
    b = softmax(np.log(flip.clip(1e-10)) * net["t_flip"] + net["b_flip"])
    # Reinsert the reference for alignment of the five relative-action predictions.
    zero = np.zeros((len(x), 1, 2, 3))
    zero[:, :, :, 0] = 1
    return align(x, a), align(x, np.concatenate((zero, b), axis=1))


def benefits(net, x):
    a, b = tables(net, x)
    fast = a[:, :, 2] + a[:, :, 4]
    success = a[:, :, 0]
    diff = np.stack([success - success[:, :1], fast[:, :1] - fast], -1)
    relative = b[..., 1] - b[..., 2]
    return diff, relative


def best(gain, weight, minimum):
    score = gain[..., 0] + weight * gain[..., 1]
    idx = np.argmax(score, axis=-1)
    return np.where(score.max(axis=-1) > minimum, idx, 0)


def geometric(x, cut, threshold):
    slow = heuristic(x) >= cut
    r = residual(x, slow)
    sign = np.where(abs(r) > threshold, np.sign(r), 0)
    return encode(slow, sign)


def load_policy(path=ROOT / "first.npz"):
    with np.load(path, allow_pickle=False) as f:
        net = dict(f)
    if not all(np.isfinite(v).all() for v in net.values()):
        raise ValueError("invalid first-gate weights")

    def policy(x):
        direct, paired = benefits(net, x)
        w = net["mix"]
        return best((1 - w) * direct + w * paired, net["weight"], net["minimum"])

    return policy


def rule(x):
    with np.load(ROOT / "geometry.npz", allow_pickle=False) as f:
        return geometric(x, float(f["cut"]), float(f["threshold"]))
