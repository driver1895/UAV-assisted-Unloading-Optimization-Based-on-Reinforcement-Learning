"""Additional check: the parent can expend its last frame outside the intervention."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from ...approach.spec import save
from ...braking.safety import terminal
from ...timing.audit import Pilot
from ...timing.control import event
from ...timing.experiment import METRICS
from .data import ROOT, CLOCK, design, part, read, environment, path, sha, check

FILE = ROOT / "background.npz"


def required(b, a):
    take = b["shots"] == 6
    take[a["row"]] = False
    return np.flatnonzero(take)


def worker(idx):
    torch.set_num_threads(1)
    spec = part(design("test"), np.repeat(idx, 3))
    spec["plan"][:, 5] = np.tile(CLOCK, len(idx))
    e = environment(spec)
    pilot = Pilot(e.n, None)
    while (e.status == 0).any():
        o = e.observe()
        if event(o).any():
            raise ValueError("trigger changed before queue intervention")
        e.step(*pilot.step(o))
    v = terminal(e)
    if not (v["shots"] == 6).all():
        raise ArithmeticError("service changed past exposure")
    return {k: v[k].reshape(-1, 3) for k in METRICS}


def load(b, a):
    with np.load(FILE, allow_pickle=False) as data:
        if data["source"].item() != sha(path("test")):
            raise ValueError("unmatched parent sample")
        r = required(b, a)
        np.testing.assert_array_equal(r, data["row"])
        for k in METRICS:
            np.testing.assert_allclose(
                data[k][:, 1], b[k][r], rtol=0, atol=1e-10 if k == "speed" else 0
            )
        return r, {k: data[k] for k in METRICS}


def main(workers):
    check()
    b, a = read("test")
    r = required(b, a)
    if not FILE.exists():
        with ProcessPoolExecutor(workers) as pool:
            results = list(
                pool.map(worker, [r[i : i + 96] for i in range(0, len(r), 96)])
            )
        save(
            FILE,
            row=r,
            source=sha(path("test")),
            **{k: np.concatenate([u[k] for u in results]) for k in METRICS},
        )
    load(b, a)
    print("background matches", len(r), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    main(p.parse_args().workers)
