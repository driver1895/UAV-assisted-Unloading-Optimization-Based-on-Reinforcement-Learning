"""Ordered, stationary-x aperture association using only delivered detections and odometry.

Ordinals count observed planes. A totally unobserved aperture cannot be numbered.
The negative ordinal is reserved for explicitly requested historical replay.
"""

import numpy as np

UNSEEN = 0
REPLAY = -1
SAME_PLANE = 0.4
NEW_PLANE = 1.25
RELEASE = 0.45


def accept(ordinal, previous, last_tick, tick, exposure_x, measured):
    """Return accepted measurements and advances. Compare at exposure, not delivery.

    Reject early glimpses through a closer aperture, isolated intermediate jumps,
    stale returns and reacquisitions behind the current plane. A missing detection
    never advances the count. No room origin, goal, gate list or elapsed schedule.
    """
    initial = ordinal == UNSEEN
    change = measured - previous
    same = abs(change) <= SAME_PLANE
    next_plane = (change >= NEW_PLANE) & (previous - exposure_x <= RELEASE)
    valid = (tick > last_tick) & np.isfinite(measured) & (measured > exposure_x)
    advance = valid & (initial | next_plane)
    return advance | (valid & same), advance


def archived(o):
    old = o.gate == REPLAY
    if old.any() and not old.all():
        raise ValueError("mixed archived and relative observations")
    return old.all()


def later(o):
    if archived(o):
        from .historical import second

        return second(o)
    return o.gate >= 2


def reserve(o, legacy_cut="reference"):
    if archived(o):
        from .historical import early

        return early(o, legacy_cut)
    return o.gate < 2


def progress(o):
    if archived(o):
        return o.xyz[:, 0]
    return o.xyz[:, 0] - o.origin_x
