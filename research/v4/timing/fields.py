"""Exact external trajectories cached locally for continuous policy updates, never observed."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import numpy as np
import torch
from ..conditional.spec import store
from .spec import RUN, BLOCK, part, fleet, sha
from .collect import read, data, file, scene, name, stamp


def source(split):
    return RUN / "paths" / sha(file(split))[:16] / name(split)


def worker(job):
    torch.set_num_threads(1)
    s, path = job
    e = fleet(**s)
    np.save(path, e.path)
    return e.frame


def prepare(split, workers):
    _, a = read(split)
    root = source(split)
    root.mkdir(exist_ok=True, parents=True)
    if (root / "ready.json").exists():
        load(split)
        return
    k = a["row"]
    s = data(split)
    jobs = [
        (part(s, k[i : i + BLOCK]), root / f"{i}.npy") for i in range(0, len(k), BLOCK)
    ]
    with ProcessPoolExecutor(workers) as pool:
        fields = None
        for j, v in enumerate(pool.map(worker, jobs)):
            i = j * BLOCK
            temp = jobs[j][1]
            chunk = np.load(temp, allow_pickle=False)
            np.testing.assert_array_equal(v, a["frame"][i : i + len(v)])
            if fields is None:
                fields = np.lib.format.open_memmap(
                    root / "paths.npy",
                    mode="w+",
                    shape=(len(k), *chunk.shape[1:]),
                    dtype=np.float64,
                )
            fields[i : i + len(chunk)] = chunk
            temp.unlink()
    fields.flush()
    store(root / "ready.json", dict(stamp=stamp(), length=len(k)))
    load(split)
    print("prepared", split, len(k), flush=True)


@lru_cache(maxsize=2)
def load(split):
    base, a = read(split)
    root = source(split)
    if json.loads((root / "ready.json").read_text()) != dict(
        stamp=stamp(), length=len(a["row"])
    ):
        raise ValueError("invalid trajectory archive")
    x = np.load(root / "paths.npy", mmap_mode="r", allow_pickle=False)
    k = np.flatnonzero(a["front"] >= 0)
    np.testing.assert_array_equal(
        x[k, a["front"][k] + 30, 1] - np.array([3.0, 2.4]), a["target"][k]
    )
    sim = scene(a, x)
    r = np.arange(len(x))
    # Reconstruct one complete gain per state from the regenerated motion field.
    y = sim.simulate(r, r % 6, 1.0)
    np.testing.assert_array_equal(y[:, 0], a["status"][r, r % 6, 2])
    np.testing.assert_allclose(y[:, 2], a["speed"][r, r % 6, 2], rtol=0, atol=1e-10)
    return base, a, sim


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    arg = p.parse_args()
    for k in ("valid", "train"):
        prepare(k, arg.workers)
