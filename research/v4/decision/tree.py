"""Exact two-decision physical replay over gate options with deterministic interventions."""

import numpy as np
from ..braking.safety import terminal
from .options import Controller, event, fixed, NUM, SIZE

FIELDS = (
    "status",
    "passed",
    "speed",
    "ticks",
    "work",
    "shots",
    "delivered",
    "front",
    "axis",
    "changed",
    "motion",
    "expired",
)
STATIC = ("frame", "path", "service")


class Branch:
    def __init__(self, e, choose):
        self.e = e
        self.ctrl = Controller(e.n, choose)

    def objects(self):
        return (
            self.e,
            self.e.track,
            self.ctrl,
            self.ctrl.forecast,
            self.ctrl.forecast.track,
        )

    def take(self, idx, choose):
        b = Branch(self.e.take(idx), choose)
        for src, dst in zip(self.objects()[2:], b.objects()[2:]):
            for name, v in vars(src).items():
                if isinstance(v, np.ndarray):
                    setattr(dst, name, v[idx].copy())
        return b

    def save(self, parent, k):
        # Each active lane pauses before the new observation is processed.
        for dst, src in zip(self.objects(), parent.objects()):
            for name, v in vars(src).items():
                if isinstance(v, np.ndarray) and name not in STATIC:
                    getattr(dst, name)[k] = v[k]

    def step(self):
        u, a = self.ctrl.step(self.e.observe())
        self.e.step(u, a)

    def prefix(self):
        out = self.take(np.arange(self.e.n), fixed())
        saved = np.zeros(self.e.n, bool)
        while (self.e.status == 0).any():
            o = self.e.observe()
            k = np.flatnonzero(event(o) & (o.gate == 2))
            if len(k):
                out.save(self, k)
                saved[k] = True
                self.e.status[k] = 4
                self.e.fresh[k] = False
                if (self.e.status != 0).all():
                    break
            self.step()
        k = np.flatnonzero(~saved)
        if len(k):
            out.save(self, k)
        if not np.array_equal(out.e.status == 0, saved):
            raise RuntimeError("lost pending decision")
        return out

    def run(self):
        while (self.e.status == 0).any():
            self.step()
        return dict(
            **terminal(self.e),
            motion=self.ctrl.motion,
            changed=self.ctrl.changed,
            expired=self.e.expired,
            action=self.ctrl.action,
            x=self.ctrl.x,
            when=self.ctrl.when,
        )


def sweep(e, batch=448):
    """A single first option is assigned per duplicate from the same original world.
    Second branches are made only when eligible. Terminal prefixes are copied unchanged.
    """
    n = e.n
    m = n * NUM
    entity = np.repeat(np.arange(n), NUM)
    first = np.tile(np.arange(NUM), n)
    b = Branch(e.take(entity), fixed(first, 0)).prefix()
    out = {}
    a = b.ctrl
    seen = b.e.status == 0
    actions = a.action[:, 0].reshape(n, NUM)
    if not ((actions == first.reshape(n, NUM)) | (actions < 0)).all():
        raise ValueError("incorrect intervention")
    out["t1"] = a.when[:, 0].reshape(n, NUM)[:, 0].copy()
    out["x1"] = a.x[:, 0].reshape(n, NUM, SIZE)[:, 0].copy()
    if not np.array_equal(out["t1"][entity], a.when[:, 0]):
        raise RuntimeError("intervention before opportunity")
    np.testing.assert_allclose(a.x[:, 0], out["x1"][entity], atol=2e-6, rtol=0)
    t2 = np.full(m, -1, np.int32)
    x2 = np.zeros((m, SIZE), "f")
    values = {}
    # First output the rows that will be broadcast (no next decision).
    silent = np.flatnonzero(~seen)

    def put(r, idx, act):
        for name in FIELDS:
            if name not in values:
                values[name] = np.empty((m, NUM), r[name].dtype)
            values[name][idx, act] = r[name]

    if len(silent):
        r = b.take(silent, fixed()).run()
        put(r, silent, 0)
        for v in values.values():
            v[silent] = v[silent, :1]
    rows = np.flatnonzero(seen)
    # Keep a full set of nine descendants together, including the second context.
    width = max(1, batch // NUM)
    for i in range(0, len(rows), width):
        selected = rows[i : i + width]
        idx = np.repeat(selected, NUM)
        act = np.tile(np.arange(NUM), len(selected))
        r = b.take(idx, fixed(0, act)).run()
        if (
            not np.array_equal(r["action"][:, 1], act)
            or (r["when"][:, 1] != b.e.ticks[idx]).any()
        ):
            raise RuntimeError("second option mismatch")
        t2[selected] = r["when"][::NUM, 1]
        x2[selected] = r["x"][::NUM, 1]
        np.testing.assert_allclose(r["x"][:, 1], x2[idx], atol=2e-6, rtol=0)
        put(r, idx, act)
    out.update(t2=t2.reshape(n, NUM), x2=x2.reshape(n, NUM, SIZE))
    out.update({name: v.reshape(n, NUM, NUM) for name, v in values.items()})
    validate(out, e.budget)
    return out


def validate(a, budget):
    n = len(budget)
    q = (n, NUM, NUM)
    if (
        any(a[k].shape != q for k in FIELDS)
        or not np.isin(a["status"], (1, 2, 3, 4)).all()
    ):
        raise ValueError("incomplete counterfactuals")
    if (
        (a["shots"] > budget[:, None, None])
        | (a["delivered"] > a["shots"])
        | (a["work"] > a["ticks"])
    ).any():
        raise ValueError("resource accounting")
    if a["changed"][:, 0, 0].any() or a["motion"][:, 0, 0].any():
        raise ValueError("reference changed")
    inactive = a["t2"] < 0
    missing = a["t1"] < 0
    for key in FIELDS:
        if not np.all(a[key][inactive] == a[key][inactive][:, :1]):
            raise ValueError("unreachable second action had an effect")
        if not np.all(a[key][missing] == a[key][missing, :1]):
            raise ValueError("unreachable first action had an effect")
    if not np.isfinite(a["x1"]).all() or not np.isfinite(a["x2"]).all():
        raise ValueError("nonfinite context")
    if (a["t1"] % 20)[~missing].any() or (a["t2"] % 20)[~inactive].any():
        raise ValueError("off clock")
    if ((a["t2"] <= a["t1"][:, None]) & ~inactive).any():
        raise ValueError("incorrect decision order")
    return n
