"""Observable-only flight controls. No access to world layout or service realization."""

import numpy as np
from .scene import GOAL
from .env import WAITS
from .passage import reserve as reserve_early


def rules(o, kind):
    if kind.startswith("wait"):
        ms = int(kind[4:])
        slot = np.flatnonzero(WAITS * 5 == ms)
        if len(slot) != 1:
            raise ValueError(kind)
        action = np.full(len(o.time), slot[0], int)
    elif kind == "budget":
        time_left = np.maximum(GOAL[0] - o.xyz[:, 0], 0.0) / 2.2
        gap = time_left / np.maximum(1, o.left) - o.delay
        action = abs(gap[:, None] - WAITS / 200).argmin(1)
    elif kind == "deadline":
        # Place an exposure before the useful view closes. Conserve remaining frames
        # when the posterior is sharp or the first opening has already had two updates.
        eta = (o.dist - 1.6) / np.maximum(o.vel[:, 0], 1.7)
        reserve = reserve_early(o) & (o.left <= 4)
        good = (o.sigma[:, 1] < 0.15) & (o.sigma[:, 0] < 0.21)
        gap = np.where(
            eta > 0.8,
            np.minimum(0.7, (eta - o.delay) * 0.53),
            np.maximum(0.0, eta - 0.08),
        )
        wait = np.where((eta < -0.15) | good | reserve, 1.2, gap)
        wait = np.where(o.known, wait, np.where(o.time < 0.5, 0.9, 0.6))
        action = abs(wait[:, None] - WAITS / 200).argmin(1)
    elif kind in ("track", "urgent"):
        # Seek two good views, then refresh before the aperture leaves the FOV.
        far = o.dist > 3.6
        no_speed = o.count[:, 1] < 2
        end = o.dist < 1.75
        wait = np.where(far, 0.4, 0.2)
        wait = np.where(no_speed & ~far, 0.0, wait)
        wait = np.where(end, 1.2, wait)
        wait = np.where(~o.known, 0.6, wait)
        wait = np.where(
            (o.left <= 4) & reserve_early(o), np.maximum(0.6, wait), wait
        )
        if kind == "urgent":
            wait = np.where((o.dist > 1.75) & (o.dist < 4) & o.known, 0.0, wait)
        action = abs(wait[:, None] - WAITS / 200).argmin(1)
    else:
        raise ValueError(kind)
    return np.where(o.eligible, action, -1)


def reference(o, mode="predict"):
    """Return raw forward/vertical commands, before shared terminal velocity limits."""
    if mode == "level":
        target = np.full(len(o.time), GOAL[2])
    elif mode == "hold":
        target = o.center[:, 1]
    elif mode == "linear":
        target = o.linear[:, 1]
    elif mode == "predict":
        target = o.target[:, 1]
    else:
        raise ValueError(mode)
    error = target - o.xyz[:, 2]
    vertical = np.clip(2.55 * error - 0.12 * o.vel[:, 2], -1.5, 1.5)
    speed = np.full(len(o.time), 2.25)
    return np.stack([speed, vertical], 1)


def command(o, move):
    """Common lateral tracking and longitudinal goal braking. No override of learned z."""
    vx = np.minimum(move[:, 0], np.maximum(0.0, 1.7 * (GOAL[0] - o.xyz[:, 0])))
    vy = np.clip(
        2.45 * (o.target[:, 0] - o.xyz[:, 1]) - 0.12 * o.vel[:, 1], -1.45, 1.45
    )
    return np.stack((vx, vy, move[:, 1]), axis=1)


def fly(cases, schedule="wait600", motion="predict", engine="auto", record=False):
    from .env import Fleet

    fleet = Fleet(cases, engine)
    trace = []
    while (fleet.status == 0).any():
        o = fleet.observe()
        slots = rules(o, schedule)
        cmd = command(o, reference(o, motion))
        shot, delivery = fleet.step(cmd, slots)
        if record:
            trace.append((o, slots, cmd, shot, delivery))
    return fleet, trace
