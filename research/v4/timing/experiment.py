"""Exact fixed-command image interventions and responsive, matched closed-loop continuations."""

import numpy as np
from ..decision.options import fixed
from ..dynamic.scene import HZ, GOAL
from ..replan.tree import Flight
from .spec import fleet, GAINS, WAIT
from .control import (
    event,
    encode,
    pack,
    updated,
    posterior,
    servo,
    offset,
    deadline,
    POST,
)
from .kernel import Scene

METRICS = ("status", "passed", "speed", "ticks", "shots", "work", "delivered")
PARENT = (1, 4)


def prefix(e):
    flight = Flight(e, fixed(*PARENT))
    snap = flight.take(np.arange(e.n), fixed(*PARENT))
    seen = np.zeros(e.n, bool)
    while (e.status == 0).any():
        o = e.observe()
        k = np.flatnonzero(event(o) & ~seen)
        if len(k):
            snap.save(flight, k)
            seen[k] = True
        e.step(*flight.ctrl.step(o))
    result = flight.run()
    k = np.flatnonzero(seen)
    base = {f: result[f] for f in METRICS}
    return base, k, snap.take(k, fixed(*PARENT)) if len(k) else None


def entry(flight):
    o = flight.e.observe()
    if not event(o).all():
        raise ValueError("invalid opportunity")
    _, slots = flight.ctrl.step(o)
    f = flight.ctrl.base.forecast
    k = np.arange(flight.e.n)
    return encode(o, f, slots, k), pack(o, f, k)


def capture(snap, prior):
    # Intervention arms receive the same pre-image tracking commands at every tick.
    # Any expired request retries immediately at the next legal tick.
    n = len(prior)
    r = np.repeat(np.arange(n), 6)
    choice = np.tile(np.arange(6), n)
    branch = snap.take(r, fixed(*PARENT))
    e = branch.e
    f = branch.ctrl.base.forecast
    pre = prior[r]
    post = np.zeros_like(pre)
    post[:, 0] = -1
    x = np.zeros((e.n, len(POST)), "f")
    tick = np.full(e.n, -1, int)
    delivered = tick.copy()
    distance = np.zeros(e.n)
    for step in range(301):
        if not (e.status == 0).any():
            break
        o = e.observe()
        if step and np.any(o.eligible & (e.expired <= snap.e.expired[r])):
            raise ValueError("unexpected second reservation")
        cmd = servo(o, pre)
        shot, done = e.step(cmd, choice if step == 0 else np.where(o.eligible, 0, -1))
        if (shot & (tick >= 0)).any():
            raise ValueError("more than one shot")
        tick[shot] = e.capture[shot]
        distance[shot] = pre[shot, 1] - o.xyz[shot, 0]
        delivered[done] = e.ticks[done]
        if done.any():
            o = e.observe()
            k = np.flatnonzero(updated(o))
            if len(k):
                f.update(o)
                post[k], x[k] = posterior(o, f, k, pre[k])
        if np.any(e.pose != e.pose[::6][r]) or np.any(e.ticks != e.ticks[::6][r]):
            raise ArithmeticError("capture changed the locked trajectory")
        if not ((e.status == 0) & (delivered < 0)).any():
            break
    else:
        raise RuntimeError("unresolved exposure")
    delta = e.work - snap.e.work[r]
    info = dict(
        at=tick,
        received=delivered,
        post=post,
        x2=x,
        distance=distance,
        work=delta,
        expired=e.expired - snap.e.expired[r],
    )
    return {k: v.reshape(n, 6, *v.shape[1:]) for k, v in info.items()}


def replay(snap, record):
    e = snap.e
    return Scene(e.pose, e.ticks, record["prior"], record["post"], e.frame, e.path)


def compact(y):
    return dict(
        status=y[..., 0].astype("i1"),
        ticks=y[..., 1].astype("i4"),
        speed=y[..., 2],
        passed=y[..., 7].astype("i1"),
    )


def fixed_scores(e, a, y):
    n = e.n
    front = y[:, 0, 0, 3].astype(int)
    # The next plane can already be visible before clearing the first opening.
    # A reference ending before plane two has no forecasting label. Keep its full outcome.
    censored = (front < 0) | (front + 30 >= e.path.shape[1])
    front[censored] = -1
    # The reference front time and target are scoring labels only.
    target = front + 30
    truth = e.path[np.arange(n), target, 1] - GOAL[1:]
    truth[censored] = 0.0
    q = offset(a["prior"], target)
    post = a["post"]
    revised = offset(post.reshape(-1, 30), np.repeat(target, 6)).reshape(n, 6, 2)
    have = post[:, :, 0] >= 0
    if not (y[:, :, 0] == y[:, 0:1, 0]).all():
        raise ValueError("zero innovation paths differ")
    old = (q - truth) ** 2
    new = (revised - truth[:, None, :]) ** 2
    old[censored] = 0.0
    new[censored] = 0.0
    lead = (front[:, None] - post[:, :, 0]) / HZ
    ontime = have[:, :, None] & (lead[:, :, None] >= deadline())
    fused = have[:, :, None] & (lead[:, :, None] >= 0)
    return dict(
        front=front,
        target=truth,
        prior_error=old,
        lead=np.where(have, lead, -10),
        ontime=ontime,
        error=np.where(ontime, new, old[:, None, :]),
        unlimited=np.where(fused, new, old[:, None, :]),
    )


def collect(s):
    base, idx, snap = prefix(fleet(**s))
    if snap is None:
        raise ValueError("no first-stage opportunities")
    e = snap.e
    x, prior = entry(snap)
    a = dict(
        row=idx,
        x1=x,
        prior=prior,
        start=e.ticks.copy(),
        pose=e.pose.copy(),
        frame=e.frame.copy(),
        prior_work=e.work.copy(),
        prior_shots=e.spent.copy(),
        prior_delivered=e.completed.copy(),
        **capture(snap, prior),
    )
    r = np.arange(e.n)[:, None, None]
    y = replay(snap, a).simulate(r, np.arange(len(WAIT))[None, :, None], GAINS)
    a.update(fixed_scores(e, a, y))
    a.update(compact(y))
    return base, a
