"""Public-state approximation of observation timing for action-dependent calibration."""

import numpy as np

from ..dynamic.scene import CFG
from ..timing.control import PRE
from ..twostep.physics import SPEED, SLOT
from ..twostep.world import WAIT


def estimates(x, g, cfg):
    """Expected camera lead differences. No simulator path or future plan is supplied."""

    def value(name):
        return x[:, PRE.index(name), None, None].astype(float)

    d = value("dist")
    initial = value("vx")
    wait = WAIT[SLOT][None, :, None]
    speed = np.minimum(CFG.max_speed, SPEED[None, :, None])
    previous = np.floor(10 * value("capture_age") + 1e-4).astype(int).clip(1, 3)
    first = np.arange(1, 4)[None, None, :]
    weight = (1 + 12 * (first == previous)) / 15.0
    returned = wait + first / 10
    # Approximate the commanded forward speed response. At the next decision,
    # the policy restores 2.55 m/s. The actual simulator remains untouched.
    tau = 0.18
    decay = np.exp(-returned / tau)
    position = d - speed * returned - (initial - speed) * tau * (1 - decay)
    velocity = speed + (initial - speed) * decay
    remaining = (position - CFG.radius - (velocity - 2.55) * tau) / 2.55
    lag = 0.12 + 0.04 * first
    intended = np.minimum(
        (position - cfg[2]) / velocity,
        np.maximum(0, position - CFG.radius) / velocity - lag - cfg[3],
    )
    late = WAIT[np.abs(intended[..., None] - WAIT).argmin(-1)]
    late = np.where(position > 0.75, late, 0.0)
    lead = remaining - late
    # Integrate the second service conditional on the first hypothetical one.
    second = np.arange(1, 4)
    conditional = (1 + 12 * (first[..., None] == second)) / 15.0
    slack = lead[..., None] - second / 10

    def average(v):
        return (v * weight).sum(-1)

    def both(v):
        return average((conditional * v).sum(-1))

    functions = [
        average(remaining.clip(-0.1, 0.9)),
        average(abs(remaining - 0.75)),
        average((remaining < 0.4).astype(float)),
        average(lead.clip(-0.1, 0.95)),
        average(abs(lead - 0.6)),
        both(slack.clip(0, 0.5)),
        both((slack > 0.25).astype(float)),
        both((slack > 0.45).astype(float)),
        both((slack < 0).astype(float)),
        average(remaining + returned),
    ]
    per_action = np.stack(functions, axis=2)
    delta = per_action - per_action[np.arange(len(x)), g, None]
    return np.concatenate([delta, np.abs(delta)], axis=2)
