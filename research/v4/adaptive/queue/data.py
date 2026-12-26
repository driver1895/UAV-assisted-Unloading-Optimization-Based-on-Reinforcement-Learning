"""Counterfactual service times on a common prefix. Only completed ages reach control."""

import json
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from ...approach.spec import save
from ...conditional.spec import store
from ...decision.options import fixed
from ...dynamic.scene import HZ, STRIDE
from ...replan.spec import BudgetFleet
from ...timing.experiment import (
    prefix,
    entry,
    capture,
    replay,
    compact,
    METRICS,
    PARENT,
)
from ...timing.spec import BLOCK, PANELS, fleet, part, sha
from ..world import ROOT as BASE, LOCAL, HERE as CODE
from ..evaluate import LOCK as ANCESTOR, freeze

ROOT = BASE / "queue"
HERE = CODE / "queue"
CLOCK = np.array([100, 200, 300]) * HZ // 1000
SPLITS = {"dev": (972001, 3840), "test": (980001, 15360)}
LOCK = ROOT / "world.json"


def design(split):
    first, n = SPLITS[split]
    rng = np.random.default_rng([49510, first])
    z = np.concatenate([rng.permutation(BLOCK) for _ in range(n // BLOCK)])
    u = rng.integers(3, size=(n, 5))
    src = np.maximum.accumulate((rng.random((n, 5)) >= 0.8) * np.arange(5), axis=1)
    times = np.take_along_axis(u, src, axis=1)
    return dict(
        keys=first + np.arange(n),
        panels=np.array(PANELS)[z // 4 % len(PANELS)],
        codes=z % 4,
        budget=np.full(n, 6),
        shock=np.full(n, -1),
        plan=np.column_stack((CLOCK[times], np.full(n, CLOCK[1]))),
    )


class Server(BudgetFleet):
    """Use the original renderer, inference server, completion queue and measurement path."""

    def _capture(self, k, masked):
        self.service[k, self.ticks[k] // STRIDE] = self.plan[k, self.spent[k]]
        super()._capture(k, masked)

    def _receive(self):
        done = super()._receive()
        k = np.flatnonzero(self.fresh)
        self.ages[k, self.completed[k] - 1] = self.ticks[k] - self.last[k]
        return done


def environment(s):
    e = fleet(**{k: v for k, v in s.items() if k != "plan"})
    m = Server.__new__(Server)
    m.__dict__.update(vars(e))
    m.plan = s["plan"].copy()
    m.delay.fill(0.2)
    m.ages = np.full_like(m.plan, -1)
    if not np.isin(m.plan, CLOCK).all() or m.plan.shape != (m.n, 6):
        raise ValueError("invalid synthetic service")
    return m


def collect(s):
    b, k, snap = prefix(environment(s))
    if snap is None:
        raise ValueError("no reached decisions")
    x, prior = entry(snap)
    e = snap.e
    if (
        np.any(e.completed != 5)
        or np.any(e.pending >= 0)
        or not (e.ages[:, 5] == -1).all()
    ):
        raise ValueError("the final decision must precede service")
    np.testing.assert_array_equal(e.ages[:, :5], s["plan"][k, :5])
    a = dict(row=k, x=x, age=e.ages[:, :5], pre=e.work.copy())
    r = np.repeat(np.arange(e.n), 3)
    fork = snap.take(r, fixed(*PARENT))
    fork.e.plan[:, 5] = np.tile(CLOCK, e.n)
    record = dict(prior=prior[r], **capture(fork, prior[r]))
    branch = replay(fork, record)
    y = compact(branch.simulate(np.arange(len(r))[:, None], np.arange(6)[None, :], 1.0))
    for name, v in {**y, **{k: record[k] for k in ("work", "at", "received")}}.items():
        a[name] = v.reshape(e.n, 3, 6)
    return b, a


def check(create=False):
    freeze()
    info = {p.name: sha(p) for p in (ANCESTOR, HERE / "data.py", ROOT / "protocol.md")}
    if create and not LOCK.exists():
        store(LOCK, info)
    if json.loads(LOCK.read_text()) != info:
        raise ValueError("queue lock changed")


def path(split):
    return ROOT / (split + ".npz")


def shard(split, i):
    return LOCAL / "queue" / sha(LOCK)[:16] / split / f"{i}.npz"


def validate(f, s):
    with np.load(f, allow_pickle=False) as d:
        if d["tag"].item() != sha(LOCK):
            raise ValueError("stale queue")
        for k, v in s.items():
            np.testing.assert_array_equal(d[k], v)
        b = {k: d["base_" + k] for k in METRICS}
        a = {
            k: d[k]
            for k in d.files
            if k not in s and not k.startswith("base_") and k != "tag"
        }
    r = a["row"]
    if np.any(np.diff(r) <= 0) or (r < 0).any() or r[-1] >= len(b["status"]):
        raise ValueError("bad alignment")
    np.testing.assert_array_equal(a["age"], s["plan"][r, :5])
    np.testing.assert_array_equal(a["age"].sum(1), a["pre"])
    np.testing.assert_allclose(a["x"][:, 4], 0.2)
    have = a["received"] >= 0
    if not np.all(a["at"] == a["at"][:, :1, :]) or np.any(have & (a["at"] < 0)):
        raise ValueError("exposure changed before the intervention")
    span = CLOCK[None, :, None]
    if (
        np.any(have & (a["received"] - a["at"] != span))
        or np.any(a["work"] > span)
        or np.any(have & (a["work"] != span))
        or np.any((a["at"] < 0) & (a["work"] != 0))
        or not np.isin(a["status"], [1, 2, 3, 4]).all()
    ):
        raise ValueError("queue timing or accounting error")
    return b, a


def read(split):
    return validate(path(split), design(split))


def worker(job):
    torch.set_num_threads(1)
    split, i = job
    f = shard(split, i)
    s = part(design(split), slice(i, i + BLOCK))
    if not f.exists():
        b, a = collect(s)
        save(f, tag=sha(LOCK), **s, **a, **{"base_" + k: v for k, v in b.items()})
    validate(f, s)
    return i


def prepare(split, workers):
    check(create=True)
    s = design(split)
    if not path(split).exists():
        pieces = []
        with ProcessPoolExecutor(workers) as pool:
            for i in pool.map(
                worker, [(split, i) for i in range(0, len(s["keys"]), BLOCK)]
            ):
                b, a = validate(shard(split, i), part(s, slice(i, i + BLOCK)))
                a["row"] += i
                pieces.append({**a, **{"base_" + k: v for k, v in b.items()}})
                if len(pieces) % 8 == 0:
                    print(split, len(pieces), flush=True)
        save(
            path(split),
            tag=sha(LOCK),
            **s,
            **{k: np.concatenate([x[k] for x in pieces]) for k in pieces[0]},
        )
    read(split)
    print("validated", split, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    for split in SPLITS:
        prepare(split, args.workers)
