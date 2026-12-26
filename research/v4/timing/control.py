"""Two causal decisions: a legal delay, then a continuous image-response gain."""

from functools import lru_cache
import numpy as np
from ..decision.options import context, FEATURES
from ..dynamic.scene import HZ, GOAL, CFG
from .spec import response, WAIT

# Public inputs only. Absolute longitudinal pose is used to form relative distance,
# never passed to either head.
PRE = FEATURES + ("nominal", "service_estimate", "front_time")
POST = FEATURES + (
    "old_y",
    "old_z",
    "innovation_delta_y",
    "innovation_delta_z",
    "new_y",
    "new_z",
    "front_time",
    "authority_y",
    "authority_z",
)


@lru_cache(maxsize=1)
def trim():
    return response()


def authority(t):
    r = trim()
    return np.stack([np.interp(t, r[:, 0], r[:, j]) for j in (1, 2)], -1)


def deadline():
    r = trim()
    return np.array([r[r[:, j] >= 0.10, 0][0] for j in (1, 2)])


def at_front(o, k):
    return np.maximum(0, o.dist[k] - CFG.radius) / np.maximum(1.5, o.vel[k, 0])


def event(o):
    return (
        o.active
        & o.eligible
        & o.known
        & (o.gate == 2)
        & (o.left == 1)
        & (o.dist > 0.75)
    )


def encode(o, f, slots, k):
    # o.age is time since capture, including queue and clock quantization.
    lag = np.clip(0.6 * o.delay[k] + 0.4 * o.age[k], 0.1, 0.30)
    return np.column_stack([context(o, f, k), slots[k], lag, at_front(o, k)]).astype(
        "f"
    )


def pack(o, f, k):
    return np.column_stack(
        [
            np.rint(f.track.stamp[k] * HZ),
            o.dist[k] + o.xyz[k, 0],
            o.available[k],
            f.bank[k, :, :, 0].reshape(len(k), 26),
        ]
    )


def offset(bank, t):
    j = np.clip((t / HZ - bank[:, 0] / HZ) / 0.2, 0, 12)
    idx = np.minimum(11, j.astype(int))
    v = bank[:, 4:].reshape(-1, 13, 2)
    r = np.arange(len(v))
    return (v[r, idx] + (j - idx)[:, None] * (v[r, idx + 1] - v[r, idx])) * bank[:, 2:4]


def posterior(o, f, k, pre):
    x = context(o, f, k)
    stamp = (o.time[k] + o.eta[k]) * HZ
    before = offset(pre, stamp)
    fresh = o.available[k] & (abs(o.track_age[k] - o.age[k, None]) < 1e-6)
    bank = pack(o, f, k)
    delta = offset(bank, stamp) - before
    remaining = at_front(o, k)
    z = np.column_stack([x, before, delta, fresh, remaining, authority(remaining)])
    return bank, z.astype("f")


def updated(o):
    return (
        o.active
        & o.fresh
        & o.known
        & (o.gate == 2)
        & (o.available & (abs(o.track_age - o.age[:, None]) < 1e-6)).any(1)
    )


def servo(o, pre, post=None, gain=None):
    d = pre[:, 1] - o.xyz[:, 0]
    eta = np.maximum(0, (d + 0.16) / np.maximum(1.5, o.vel[:, 0]))
    t = (o.time + eta) * HZ
    target = offset(pre, t)
    if post is not None:
        valid = (post[:, 0] >= 0) & (post[:, 0] <= np.rint(o.time * HZ))
        target[valid] += gain[valid, None] * (
            offset(post[valid], t[valid]) - target[valid]
        )
    target[d <= -0.69] = 0
    cmd = 3.4 * (GOAL[1:] + target - o.xyz[:, 1:]) - 0.30 * o.vel[:, 1:]
    vx = np.minimum(2.55, np.maximum(0, 1.7 * (GOAL[0] - o.xyz[:, 0])))
    return np.column_stack([vx, cmd[:, 0].clip(-1.45, 1.45), cmd[:, 1].clip(-1.7, 1.7)])


def geometry(x, site=2.05, margin=0.35):
    def get(k):
        return x[:, PRE.index(k), None].astype(float)

    speed = get("vx").clip(1.5, 3.0)
    time = np.minimum(
        (get("dist") - site) / speed,
        get("front_time") - get("service_estimate") - margin,
    )
    return np.abs(WAIT - time).argmin(1)
