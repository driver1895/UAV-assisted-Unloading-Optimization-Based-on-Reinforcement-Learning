"""Preserve the registered age-based late control and separately rerun exact 4.9H static."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from ..adaptive.queue.policy import impute
from ..approach.spec import save
from ..braking.safety import terminal
from ..timing.audit import Pilot
from ..timing.control import geometry
from ..timing.experiment import METRICS
from .world import environment, design, part, BLOCK, ROOT
from .data import tag
from .live import Late
from .freeze import freeze


class Static(Late):
    def schedule(self, x):
        return geometry(impute(x, 0.2), 2.4, 0.5)


def worker(job):
    torch.set_num_threads(1)
    split, i = job
    e = environment(part(design(split), slice(i, i + BLOCK)))
    p = Pilot(e.n, Static())
    while np.any(e.status == 0):
        e.step(*p.step(e.observe()))
    y = terminal(e)
    return {k: y[k] for k in METRICS}


def path(split):
    return ROOT / "tables" / ("static_" + split + ".npz")


def read(split):
    with np.load(path(split), allow_pickle=False) as d:
        if d["tag"].item() != tag(split):
            raise ValueError("unmatched supplement")
        np.testing.assert_array_equal(d["keys"], design(split)["keys"])
        return {k: d[k] for k in METRICS}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=2)
    freeze()
    with ProcessPoolExecutor(p.parse_args().workers) as pool:
        for split in ("test", "six"):
            if not path(split).exists():
                s = design(split)
                out = list(
                    pool.map(
                        worker, [(split, i) for i in range(0, len(s["keys"]), BLOCK)]
                    )
                )
                save(
                    path(split),
                    keys=s["keys"],
                    tag=tag(split),
                    **{k: np.concatenate([v[k] for v in out]) for k in METRICS},
                )
            read(split)
            print(split, "static ok", flush=True)
