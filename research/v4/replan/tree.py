"""Fork only reached events. Always snapshot before consuming the delivered observation."""

import numpy as np
from ..decision.options import NUM, fixed
from ..decision.tree import Branch, FIELDS, validate
from .control import Revision, SIZE


class Flight(Branch):
    def __init__(self, e, choose, kind="gru", initial="team", aligned=True):
        self.e = e
        self.ctrl = Revision(e.n, choose, kind, initial, aligned)

    def objects(self):
        b = self.ctrl.base
        return self.e, self.e.track, self.ctrl, b, b.forecast, b.forecast.track

    def take(self, idx, choose):
        c = self.ctrl
        b = Flight(self.e.take(idx), choose, c.kind, c.initial, c.aligned)
        for src, dst in zip(self.objects()[2:], b.objects()[2:]):
            for name, v in vars(src).items():
                if isinstance(v, np.ndarray):
                    setattr(dst, name, v[idx].copy())
        return b

    def stop_before_second(self):
        snapshot = self.take(np.arange(self.e.n), fixed())
        saved = np.zeros(self.e.n, bool)
        while (self.e.status == 0).any():
            o = self.e.observe()
            k = np.flatnonzero(self.ctrl.trigger(o, 1))
            if len(k):
                snapshot.save(self, k)
                saved[k] = True
                self.e.status[k] = 4
                self.e.fresh[k] = False
                if not (self.e.status == 0).any():
                    break
                o = self.e.observe()
            self.e.step(*self.ctrl.step(o))
        snapshot.save(self, np.flatnonzero(~saved))
        np.testing.assert_array_equal(snapshot.e.status == 0, saved)
        return snapshot


def sweep(e, width=448):
    n = e.n
    ix = np.repeat(np.arange(n), NUM)
    acts = np.tile(np.arange(NUM), n)
    b = Flight(e.take(ix), fixed(acts, 0)).stop_before_second()
    c = b.ctrl
    t1 = c.when[::NUM, 0].copy()
    x1 = c.x[::NUM, 0].copy()
    np.testing.assert_array_equal(c.when[:, 0], t1[ix])
    np.testing.assert_allclose(c.x[:, 0], x1[ix], rtol=0, atol=2e-6)
    np.testing.assert_array_equal(c.action[:, 0], np.where(t1[ix] < 0, -1, acts))
    seen = b.e.status == 0
    t2 = np.full(len(ix), -1, np.int32)
    x2 = np.zeros((len(ix), SIZE), "f")
    data = {}

    def put(r, rows, cols):
        for f in FIELDS:
            if f not in data:
                data[f] = np.empty((len(ix), NUM), dtype=r[f].dtype)
            data[f][rows, cols] = r[f]

    terminal = np.flatnonzero(~seen)
    if len(terminal):
        put(b.take(terminal, fixed()).run(), terminal, 0)
        for v in data.values():
            v[terminal] = v[terminal, :1]
    live = np.flatnonzero(seen)
    size = max(1, width // NUM)
    for start in range(0, len(live), size):
        rows = live[start : start + size]
        idx = np.repeat(rows, NUM)
        act = np.tile(np.arange(NUM), len(rows))
        out = b.take(idx, fixed(0, act)).run()
        np.testing.assert_array_equal(out["action"][:, 1], act)
        np.testing.assert_array_equal(out["when"][:, 1], b.e.ticks[idx])
        x2[rows] = out["x"][::NUM, 1]
        t2[rows] = out["when"][::NUM, 1]
        np.testing.assert_allclose(out["x"][:, 1], x2[idx], atol=2e-6, rtol=0)
        put(out, idx, act)
    a = {f: v.reshape(n, NUM, NUM) for f, v in data.items()}
    a.update(t1=t1, t2=t2.reshape(n, NUM), x1=x1, x2=x2.reshape(n, NUM, SIZE))
    validate(a, e.budget)
    if (a["shots"] > b.e.budget.reshape(n, NUM, 1)).any():
        raise ValueError("overspent earlier committed capacity")
    return a
