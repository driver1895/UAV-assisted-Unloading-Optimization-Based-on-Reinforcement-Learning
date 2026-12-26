"""Reachable two-shot branches. Keep a terminal record even when no revision is possible."""

import numpy as np
from ..braking.safety import terminal
from ..decision.options import fixed
from ..dynamic.scene import GOAL
from ..replan.tree import Flight
from ..timing.control import encode, pack, servo, updated, event, PRE, POST
from ..timing.experiment import entry, capture, PARENT, METRICS
from .world import environment
from .physics import A, B, C, SPEED, SLOT, integrate


def first(o):
    return (
        o.active
        & o.eligible
        & o.known
        & (o.gate == 2)
        & (o.left == 2)
        & (o.dist > 0.75)
    )


def before(o, prior, speed):
    cmd = servo(o, prior)
    cmd[:, 0] = np.minimum(speed, np.maximum(0.0, 1.7 * (GOAL[0] - o.xyz[:, 0])))
    return cmd


def prefix(e):
    f = Flight(e, fixed(*PARENT))
    snap = f.take(np.arange(e.n), fixed(*PARENT))
    seen = np.zeros(e.n, bool)
    while np.any(e.status == 0):
        o = e.observe()
        k = np.flatnonzero(first(o) & ~seen)
        if len(k):
            snap.save(f, k)
            seen[k] = True
        e.step(*f.ctrl.step(o))
    y = terminal(e)
    k = np.flatnonzero(seen)
    return (
        {name: y[name] for name in METRICS},
        k,
        snap.take(k, fixed(*PARENT)) if len(k) else None,
    )


def start(snap):
    e = snap.e
    o = e.observe()
    if not first(o).all():
        raise ValueError("invalid stage one")
    _, slots = snap.ctrl.step(o)
    k = np.arange(e.n)
    f = snap.ctrl.base.forecast
    return encode(o, f, slots, k), pack(o, f, k)


def transition(snap, prior, actions):
    """Save the next decision before processing its packet. Unreached branches run to end."""
    stage = snap.take(np.arange(snap.e.n), fixed(*PARENT))
    e = snap.e
    f = snap.ctrl.base.forecast
    n = e.n
    second = np.zeros(n, bool)
    tick = np.full(n, -1, int)
    received = np.full(n, -1, int)
    for step in range(301):
        if not np.any(e.status == 0):
            break
        o = e.observe()
        if step:
            k = np.flatnonzero(event(o))
            if len(k):
                stage.save(snap, k)
                second[k] = True
                e.status[k] = 4
                e.fresh[k] = False
                if not (e.status == 0).any():
                    break
                o = e.observe()
            if o.fresh.any():
                f.update(o)
                k = np.flatnonzero(updated(o))
                if len(k):
                    prior[k] = pack(o, f, k)
        # If too late to revise, spend the next slot immediately, with standard feedback.
        speed = np.where(
            o.left >= 2,
            SPEED[actions],
            np.where(o.eligible | (o.left == 0), 2.55, SPEED[actions]),
        )
        cmd = before(o, prior, speed)
        shot, done = e.step(
            cmd, SLOT[actions] if step == 0 else np.where(o.eligible, 0, -1)
        )
        new = shot & (tick < 0)
        tick[new] = e.capture[new]
        new = done & (received < 0)
        received[new] = e.ticks[new]
    else:
        raise ArithmeticError("stage one did not finish")
    end = terminal(e)
    k = np.flatnonzero(second)
    return k, stage.take(k, fixed(*PARENT)) if len(k) else None, tick, received, end


def outcomes(fork):
    """Only called on reached second appointments. Compute each image before varying gains."""
    e = fork.e
    x, prior = entry(fork)
    z = capture(fork, prior)
    y = integrate(e, prior, z["post"])
    return dict(
        x2=x,
        t2=e.ticks,
        x3=z["x2"],
        use=z["post"][:, :, 0].astype(int),
        at=z["at"],
        recv=z["received"],
        shots=e.spent[:, None] + (z["at"] >= 0),
        delivered=e.completed[:, None] + (z["received"] >= 0),
        work=e.work[:, None] + z["work"],
        status=y[..., 0].astype("i1"),
        ticks=y[..., 1].astype("i2"),
        speed=y[..., 2],
        passed=y[..., 3].astype("i1"),
    )


def collect(s, width=112):
    b, k, first_stage = prefix(environment(s))
    if not len(k):
        raise ValueError("empty opportunity block")
    x, prior = start(first_stage)
    a = dict(row=k, x1=x, t1=first_stage.e.ticks.copy())
    index = np.repeat(np.arange(len(k)), A)
    action = np.tile(np.arange(A), len(k))
    n = len(index)
    flat = dict(
        t2=np.full(n, -1, int),
        x2=np.zeros((n, len(PRE)), "f"),
        x3=np.zeros((n, B, len(POST)), "f"),
        at=np.full((n, B), -1, int),
        recv=np.full((n, B), -1, int),
        use=np.full((n, B), -1, int),
        first_at=np.full(n, -1, int),
        first_recv=np.full(n, -1, int),
    )
    for field in METRICS:
        decision = field in ("shots", "delivered", "work")
        dtype = {"speed": float, "ticks": "i2", "work": "i2"}.get(field, "i1")
        flat[field] = np.empty((n, B) if decision else (n, B, C), dtype=dtype)
    for i in range(0, n, width):
        sl = slice(i, i + width)
        r = index[sl]
        branch = first_stage.take(r, fixed(*PARENT))
        q, fork, t, recv, out = transition(branch, prior[r], action[sl])
        flat["first_at"][sl] = t
        flat["first_recv"][sl] = recv
        for name in METRICS:
            u = out[name]
            flat[name][sl] = u.reshape((len(r),) + (1,) * (flat[name].ndim - 1))
        if fork is not None:
            for name, v in outcomes(fork).items():
                flat[name][i + q] = v
    a.update({name: v.reshape(len(k), A, *v.shape[1:]) for name, v in flat.items()})
    return b, a


def validate(b, a, s):
    r = a["row"]
    ok = a["t2"] >= 0
    have = a["use"] >= 0
    if (
        np.any(np.diff(r) <= 0)
        or r[0] < 0
        or r[-1] >= len(s["keys"])
        or np.any(a["t1"] % 20)
        or np.any(a["t2"][ok] % 20)
        or not np.all(a["x1"][:, 2] == 2)
        or not np.all(a["x2"][ok][:, 2] == 1)
        or not np.isfinite(a["x3"]).all()
        or not np.isfinite(a["speed"]).all()
        or not np.isin(a["status"], [1, 2, 3, 4]).all()
        or not np.isin(b["status"], [1, 2, 3, 4]).all()
    ):
        raise ValueError("bad tree")
    if (
        np.any(a["shots"] > s["budget"][r, None, None])
        or np.any(a["delivered"] > a["shots"])
        or np.any(a["work"][..., None] > a["ticks"])
        or np.any(a["work"] < 0)
        or np.any((a["at"] >= 0) & (a["at"] < a["t2"][:, :, None]))
        or np.any((a["first_at"] >= 0) & (a["first_at"] < a["t1"][:, None]))
        or np.any(ok & ((a["first_recv"] < 0) | (a["first_recv"] > a["t2"])))
        or np.any(have & (a["use"] != a["recv"]))
    ):
        raise ValueError("invalid clock or accounting")
    for name in ("status", "speed", "passed", "ticks"):
        m = a[name]
        if not (
            np.all(m[~have] == m[~have][:, :1]) and np.all(m[~ok] == m[~ok][:, :1, :1])
        ):
            raise ValueError("unavailable feedback changed execution")
    for key, recv, j in (("first_at", "first_recv", 2), ("at", "recv", 1)):
        valid = a[recv] >= 0
        durations = s["plan"][r, s["budget"][r] - j]
        interval = durations.reshape((len(r),) + (1,) * (valid.ndim - 1))
        if np.any(valid & ((a[key] < 0) | (a[recv] - a[key] != interval))):
            raise ValueError("service realization changed")
    return b, a
