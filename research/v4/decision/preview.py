"""A low-order, observable-only timing model. It cannot consult future queue or gate data."""

import numpy as np
from .options import NUM, SIZE, RESOURCE, FEATURES, MS

EXTRA = NUM * 10
DIM = SIZE + EXTRA


def preview(x):
    """Candidate exposure lead, age, speed, remaining resource and distance to a useful view.

    Integrate only the longitudinal response between approximate appointment
    events. The real forecaster and reward are never run inside this preview.
    """
    n = len(x)
    if x.shape != (n, SIZE):
        raise ValueError("expected one public vector per gate")

    def at(name):
        return x[:, FEATURES.index(name), None].astype(float)

    code = np.arange(NUM)[None, :]
    rule, mode = code // 3, code % 3
    first = at("gate") == 0
    left = at("remaining")
    d = at("dist")
    v = at("vx").clip(0.6, 3.0)
    count = at("count_z")
    # Last exposure age can include waiting for the next legal clock tick.
    lag = (0.35 * at("delay") + 0.65 * at("capture_age")).clip(0.1, 0.3)
    service = np.clip(np.ceil((lag - 0.00001) * 10) / 10, 0.1, 0.3)
    active = left > 0
    features = []

    def move(d, v, dt):
        goal = np.where(
            mode == 0,
            2.55,
            np.where(
                mode == 1,
                np.where(d > 1.32, 2.94, 2.22),
                np.where(d > 2.15, 1.94, 2.74),
            ),
        )
        change = (goal - v) * (1.0 - np.exp(-dt / 0.29))
        next_v = v + np.clip(change, -2.6 * dt, 2.6 * dt)
        return d - 0.5 * dt * (v + next_v), next_v

    for i in range(3):
        base = np.where(
            d > 3.3, np.where(first, 0.6, 0.4), np.where(count < 2, 0.0, 0.2)
        )
        base = np.where(d < 1.8, 1.2, base)
        base = np.where(first & (left <= 3), np.maximum(0.6, base), base)
        free = left - 2 * first
        site = np.where((rule == 2) & (free >= 2) & (d > 3.55), 3.15, 1.85)
        wait = np.where(
            (d < 1.41) | (free < 1),
            np.where(first, (d + 1.26) / v.clip(1.9, 2.93), 1.2),
            (d - site) / v.clip(1.9, 2.93),
        )
        slot = np.searchsorted((MS[:-1] + MS[1:]) * 0.5, wait)
        wait = np.where(rule == 0, base, MS[slot])
        exposure, speed = move(d, v, wait)
        after, v = move(exposure, speed, service)
        take = active & (d > -0.69)
        useful = take & (exposure > 1.25)
        features.extend(
            [
                np.where(take, exposure.clip(-2, 5), 0),
                np.where(useful, np.exp(-(((exposure - 1.98) / 0.62) ** 2)), 0),
                np.where(take, after.clip(-2, 4), 0),
            ]
        )
        left = left - take
        active = take & (left > 0)
        count = count + useful
        d = after
    features.append(left)
    return np.stack(features, axis=2).reshape(n, EXTRA).astype("f")


def encode(x, arm):
    if x.shape[-1] != SIZE:
        raise ValueError("unrecognized observation")
    q = np.ascontiguousarray(x.reshape(-1, SIZE), dtype="f")
    if arm == "blind":
        q = q.copy()
        # The underlying DT and pacing skills still enforce the real physical budget.
        q[:, RESOURCE] = 0
        q[:, FEATURES.index("remaining")] = np.where(q[:, 0] == 0, 5, 2)
    if arm == "raw":
        f = np.zeros((len(q), EXTRA), dtype="f")
    else:
        f = np.concatenate(
            [preview(v) for v in np.array_split(q, max(1, (len(q) + 4095) // 4096))]
        )
    return np.column_stack((q, f)).reshape(*x.shape[:-1], DIM)
