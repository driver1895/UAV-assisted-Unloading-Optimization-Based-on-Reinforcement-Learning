"""Safety endpoints for the two-aperture fleet. No policy or training dependencies."""

import numpy as np
from ..dynamic.scene import HORIZON, HZ, CFG, contact_axis, contact_axes


def closing(frame, pose, centers):
    """Bounds across possible surface normals in the final 5 ms contact segment."""
    if abs(pose[0] - (frame[0] - CFG.radius)) < 1e-7:
        return True, abs(pose[3]), abs(pose[3]), False
    possible = contact_axes(frame, pose, centers)
    relative = pose[4:6] - HZ * (centers[1] - centers[0])
    speed = abs(relative[possible])
    return False, speed.min(), speed.max(), bool(possible.all())


def terminal(e):
    """One row per flight. Speed is the realized velocity, never a command."""
    status, passed = e.status, e.passed
    if not (
        np.isin(status, (1, 2, 3, 4)).all()
        and np.isin(passed, (0, 1, 2)).all()
        and (passed[status == 1] == 2).all()
        and (passed[status == 2] < 2).all()
    ):
        raise ValueError("invalid or unfinished flight")
    if not (
        (0 <= e.completed)
        & (e.completed <= e.spent)
        & (e.spent <= e.budget)
        & (0 <= e.work)
        & (e.work <= e.ticks)
        & (e.ticks <= HORIZON)
    ).all():
        raise ValueError("invalid accounting")
    speed = np.linalg.norm(e.pose[:, 3:6], axis=1)
    if not np.isfinite(speed).all():
        raise ValueError("nonfinite speed")
    front = np.zeros(e.n, bool)
    axis = np.zeros(e.n, np.int8)
    for i in np.flatnonzero(status == 2):
        g, t = passed[i], e.ticks[i]
        f = e.frame[i, g]
        front[i] = abs(e.pose[i, 0] - (f[0] - CFG.radius)) < 1e-7
        label = contact_axis(f, e.pose[i], e.path[i, t - 1 : t + 1, g])
        axis[i] = {"lateral": 1, "height": 2, "both": 3}[label]
    return dict(
        status=status.copy(),
        passed=passed.copy(),
        speed=speed,
        front=front,
        axis=axis,
        ticks=e.ticks.copy(),
        shots=e.spent.copy(),
        delivered=e.completed.copy(),
        work=e.work.copy(),
    )


def endpoints(r):
    """All rates have a mission denominator, including speed-threshold events."""
    status = r["status"]
    passed = r["passed"]
    speed = r["speed"]
    ok, hit, boundary, timeout = (status == j for j in range(1, 5))
    g1, g2 = hit & (passed == 0), hit & (passed == 1)
    if not (ok | g1 | g2 | boundary | timeout).all():
        raise ValueError("terminal outcomes do not partition the sample")
    return {
        k: np.asarray(v, float)
        for k, v in dict(
            success=ok,
            collision=hit,
            g1=g1,
            g2=g2,
            boundary=boundary,
            timeout=timeout,
            g1_pass=passed >= 1,
            g1_front=g1 & r["front"],
            g1_inside=g1 & ~r["front"],
            g1_z=g1 & (r["axis"] == 2),
            g1_y=g1 & (r["axis"] == 1),
            g1_both=g1 & (r["axis"] == 3),
            collision_v2=hit * speed**2,
            boundary_v2=boundary * speed**2,
            legacy_fast=(hit | boundary) & (speed >= 2.3),
            elapsed_s=r["ticks"] / HZ,
            penalized_s=np.where(ok, r["ticks"], HORIZON) / HZ,
            shots=r["shots"],
            delivered=r["delivered"],
            busy_s=r["work"] / HZ,
        ).items()
    }


def tail_mean(values, fraction=0.05):
    """Average of the worst fraction of all missions, splitting the boundary atom."""
    x = np.sort(np.asarray(values, float).ravel())[::-1]
    if not (len(x) and np.isfinite(x).all() and 0 < fraction <= 1):
        raise ValueError("invalid distribution or fraction")
    mass = len(x) * fraction
    k = int(mass)
    return (x[:k].sum() + (mass - k) * x[min(k, len(x) - 1)]) / mass


def describe(r):
    v = endpoints(r)
    speed = r["speed"][r["status"] == 2]
    seconds = v["elapsed_s"][r["status"] == 1]
    out = {k: x.mean() for k, x in v.items()}
    out.update(
        n=r["status"].size,
        collisions=len(speed),
        successful_s=seconds.mean() if len(seconds) else None,
        collision_speed=speed.mean() if len(speed) else None,
        tail5_v2=tail_mean(v["collision_v2"]),
    )
    for p in (50, 90, 95, 99):
        out[f"collision_p{p}"] = np.percentile(speed, p) if len(speed) else None
    for t in (1.5, 1.8, 2.0, 2.1, 2.3, 2.5, 2.7):
        out[f"collision_ge_{t}"] = (speed >= t).sum() / r["status"].size
    return out
