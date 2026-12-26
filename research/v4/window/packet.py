"""Compact decision record. Inputs are exclusively those available to the onboard controller."""

import numpy as np
from ..dynamic.scene import GOAL, HZ
from ..approach.runtime import encode, SIGNS

# memory.encode has 47 columns. Times of measurement are relative to this instant.
WIDTH = 66


def packet(o, memory, k, cmd, action):
    x = memory.encode(o, k, np.zeros(len(k)))
    out = np.column_stack(
        (
            x,
            o.xyz[k, 1:] - GOAL[1:],
            o.vel[k],
            o.tilt[k],
            o.dist[k],
            cmd[k],
            action,
            o.left[k],
            o.busy[k],
            o.elapsed[k],
            o.reservation[k],
            o.delay[k],
            o.eta[k],
        )
    ).astype("f")
    if out.shape != (len(k), WIDTH) or not np.isfinite(out).all():
        raise ValueError("invalid risk inputs")
    return out


def decisions(o, ctrl, cmd):
    """Yield one event per freshly committed action of the 4.9A-R controller.

    Call after ctrl.step and before advancing the world. The clock and the
    action records are the controller's own. No simulator handle is needed.
    """
    now = np.rint(o.time * HZ).astype(int)
    second = np.flatnonzero(o.active & (ctrl.late.tick == now))
    for g, k in enumerate((ctrl.recent, second)):
        if not len(k):
            continue
        order = (
            ctrl.choice[k]
            if not g
            else encode(ctrl.late.selected[k], ctrl.late.sign[k])
        )
        scale = (order >= 3) * (0.5 if g == 0 else 1.0)
        action = np.column_stack([scale, SIGNS[order % 3]])
        yield k, g, packet(o, ctrl.late.memory, k, cmd, action)
