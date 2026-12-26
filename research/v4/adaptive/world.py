"""Paired load streams and full physical outcomes. The controller never sees these keys."""

from pathlib import Path
from functools import lru_cache
import json
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from ..approach.spec import save
from ..conditional.spec import store
from ..decision.spec import LAB
from ..timing.experiment import collect
from ..timing.spec import BLOCK, PANELS, fleet, part, sha
from ..timing.collect import verify
from ..timing.latency.study import LOCK as PARENT, check as parent, FIELDS
from ..timing.latency.world import simulate, LAGS

ROOT = LAB / "research/results49h"
LOCAL = LAB / "runs/49h"
HERE = Path(__file__).parent
LOCK = ROOT / "world.json"
TABLE = ROOT / "flights.npz"
SESSIONS = 128
N = BLOCK * SESSIONS
REGIMES = ("persistent", "shuffled", "iid")


def design():
    rng = np.random.default_rng(49501)
    z = np.concatenate([rng.permutation(BLOCK) for _ in range(SESSIONS)])
    return dict(
        keys=951001 + np.arange(N),
        panels=np.array(PANELS)[z // 4 % len(PANELS)],
        codes=z % 4,
        budget=np.full(N, 6),
        shock=np.full(N, -1),
    )


def streams():
    x = np.empty((SESSIONS, BLOCK), dtype=np.int8)
    y, z = np.empty_like(x), np.empty_like(x)
    for i in range(SESSIONS):
        rng = np.random.default_rng([49502, i])
        u = rng.integers(3, size=BLOCK)
        redraw = rng.random(BLOCK) >= 0.88
        change = np.where(redraw, np.arange(BLOCK), 0)
        x[i] = u[np.maximum.accumulate(change)]
        y[i] = rng.permutation(x[i])
        z[i] = rng.integers(3, size=BLOCK)
    return dict(zip(REGIMES, (x, y, z), strict=True))


def check(create=False):
    parent()
    info = dict(
        sources={
            p.name: sha(p) for p in (PARENT, ROOT / "protocol.md", HERE / "world.py")
        },
        sessions=SESSIONS,
        size=BLOCK,
        first=int(design()["keys"][0]),
        lags=list(LAGS),
    )
    if create and not LOCK.exists():
        store(LOCK, info)
    if json.loads(LOCK.read_text()) != info:
        raise ValueError("changed simulation protocol")


@lru_cache(maxsize=1)
def tag():
    return sha(LOCK)


def shard(i):
    return LOCAL / tag()[:16] / f"{i}.npz"


def validate(path, s):
    b, a = verify(path, s, tag())
    for ms in LAGS[1:]:
        status = a[f"status_{ms}"]
        if (
            status.shape != (len(a["row"]), 6)
            or not np.isin(status, [1, 2, 3, 4]).all()
        ):
            raise ValueError("invalid delayed branch")
        # Until release all six branches fly on the same old forecast.
        t = a["post"][:, :, 0]
        no = (t < 0) | (t + ms // 5 >= a["ticks"][:, :, 0])
        for name in FIELDS:
            v = a[f"{name}_{ms}"]
            np.testing.assert_array_equal(v[no], a[name][:, :, 0][no])
    return b, a


def worker(i):
    torch.set_num_threads(1)
    s = part(design(), slice(i, i + BLOCK))
    f = shard(i)
    if not f.exists():
        b, a = collect(s)
        e = fleet(**part(s, a["row"]))
        np.testing.assert_array_equal(e.frame, a["frame"])
        for ms in LAGS[1:]:
            for name, v in simulate(a, e.path, ms).items():
                a[f"{name}_{ms}"] = v
        save(f, tag=tag(), **s, **a, **{"base_" + k: v for k, v in b.items()})
    validate(f, s)
    return i


def read():
    return validate(TABLE, design())


def main(workers):
    check(create=True)
    if not TABLE.exists():
        s = design()
        chunks = []
        with ProcessPoolExecutor(workers) as pool:
            for i in pool.map(worker, range(0, N, BLOCK)):
                b, a = validate(shard(i), part(s, slice(i, i + BLOCK)))
                a["row"] += i
                chunks.append({**a, **{"base_" + k: v for k, v in b.items()}})
                if len(chunks) % 8 == 0:
                    print(len(chunks), "/", SESSIONS, flush=True)
        save(
            TABLE,
            **s,
            tag=tag(),
            **{k: np.concatenate([v[k] for v in chunks]) for k in chunks[0]},
        )
    read()
    print("validated", N, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=5)
    main(p.parse_args().workers)
