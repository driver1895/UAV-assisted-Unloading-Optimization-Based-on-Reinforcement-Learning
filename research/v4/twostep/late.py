"""Run the frozen 4.9H geometry from takeoff without opening any two-step table."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from ..approach.spec import save
from ..timing.experiment import METRICS
from .world import design, environment, BLOCK, part, ROOT
from .data import tag
from .live import fly


def path(split):
    return ROOT / "tables" / ("late_" + split + ".npz")


def worker(job):
    torch.set_num_threads(1)
    split, i = job
    e = environment(part(design(split), slice(i, i + BLOCK)))
    return fly(e, "late", 0, None)[0]


def read(split):
    with np.load(path(split), allow_pickle=False) as d:
        if d["tag"].item() != tag(split):
            raise ValueError("wrong baseline")
        np.testing.assert_array_equal(d["keys"], design(split)["keys"])
        return {k: d[k] for k in METRICS}


def main(splits, workers):
    from .freeze import freeze

    freeze()
    with ProcessPoolExecutor(workers) as pool:
        for split in splits:
            if not path(split).exists():
                s = design(split)
                tasks = [(split, i) for i in range(0, len(s["keys"]), BLOCK)]
                out = list(pool.map(worker, tasks))
                save(
                    path(split),
                    tag=tag(split),
                    keys=s["keys"],
                    **{k: np.concatenate([v[k] for v in out]) for k in METRICS},
                )
            read(split)
            print(split, "late ok", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    main(("test", "six"), args.workers)
