"""Physical layout registry. Each row is one new flight, never one replicated gate."""

from dataclasses import dataclass
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import numpy as np
import torch
from ..approach.spec import save
from .spec import SEEDS, ROOT, RUN, PANELS, TRAIN, assign, layouts, sha
from .flight import ARMS, run, path
from .world import fleet


@dataclass(frozen=True)
class Group:
    split: str
    seed: int
    i: int
    keys: np.ndarray
    panels: np.ndarray
    codes: np.ndarray

    def file(self, arm, step=96):
        return RUN / self.split / arm / f"s{self.seed}_{self.i}_{step}.npz"


def jobs(split):
    keys = layouts(split)
    if split == "dev":
        for s in SEEDS:
            yield Group(split, s, 0, *assign(keys, 0, 495))
    elif split == "risk":
        for s, chunk in enumerate(np.split(keys, 5)):
            for i, k in enumerate(np.split(chunk, 8)):
                yield Group(split, s, i, *assign(k, s, int(k[0])))
    elif split in ("cal", "stream"):
        study = split == "stream"
        families = PANELS if study else TRAIN
        for session, k in enumerate(np.split(keys, 20 if study else 5)):
            rng = np.random.default_rng([49045, int(k[0])])
            order = rng.permutation(families)
            for i, part in enumerate(np.split(k, len(families))):
                yield Group(
                    split,
                    session % 5,
                    session * len(order) + i,
                    part,
                    np.repeat(order[i], len(part)),
                    rng.permutation(len(part)) % 4,
                )
    elif split == "test":
        codes = np.random.default_rng(49046).permutation(len(keys)) % 4
        for p, panel in enumerate(PANELS):
            for s in SEEDS:
                for i, k in enumerate(np.split(keys, 2)):
                    yield Group(
                        split,
                        s,
                        2 * p + i,
                        k,
                        np.repeat(panel, len(k)),
                        np.split(codes, 2)[i],
                    )
    else:
        raise ValueError(split)


def signature(g, arm, step):
    here = ROOT.parent / "v4" / "joint"
    paths = [
        here / f"{n}.py"
        for n in (
            "flight",
            "screen",
            "policy",
            "spec",
            "world",
            "memory",
            "predict",
            "cohort",
        )
    ]
    if arm in ("S", "M", "J"):
        paths.append(path(g.seed, arm, step))
    paths.extend((ROOT / "forecast.pt", ROOT / "timing.pt"))
    return "".join(sha(p) for p in paths)


def one(data):
    g, arms, step = data
    torch.set_num_threads(1)
    base = fleet(g.keys, g.panels, g.codes)
    for name in arms:
        monitor = g.split in ("risk", "cal", "stream") or (
            g.split == "test" and name in ("P", "J")
        )
        data = run(base.take(np.arange(base.n)), g.seed, name, step, monitor)
        save(
            g.file(name, step),
            **data,
            keys=g.keys,
            panels=g.panels,
            codes=g.codes,
            seed=np.full(base.n, g.seed),
            signature=signature(g, name, step),
            arm=name,
            step=step,
        )
    return base.n * len(arms)


def read(g, arm="J", step=96, verify=True):
    with np.load(g.file(arm, step), allow_pickle=False) as z:
        if (str(z["arm"]), int(z["step"])) != (arm, step) or (
            verify and str(z["signature"]) != signature(g, arm, step)
        ):
            raise ValueError("incompatible evaluation archive")
        v = {k: z[k] for k in z.files if k not in ("signature", "arm", "step")}
    if (
        not all(
            np.array_equal(v[x], getattr(g, x)) for x in ("keys", "panels", "codes")
        )
        or not (v["seed"] == g.seed).all()
    ):
        raise ValueError("unpaired layout")
    return v


def join(groups):
    rows = list(groups)
    if not rows:
        raise ValueError("no groups")
    return {k: np.concatenate([v[k] for v in rows]) for k in rows[0]}


def verify_lock():
    lock = json.loads((ROOT / "lock.json").read_text(encoding="utf8"))
    if not lock["files"] or {p for p in lock["files"] if p.endswith("protocol.md")} != {
        "research/results49d/protocol.md"
    }:
        raise ValueError("protocol missing")
    for f, digest in lock["files"].items():
        if sha(ROOT.parents[1] / f) != digest:
            raise RuntimeError(f"lock mismatch {f}")
    return lock


def schedule(split, workers, arms=None, step=96, resume=False):
    if split in ("test", "stream"):
        verify_lock()
    if step != 96 and split != "dev":
        raise ValueError("checkpoint inspection is dev only")
    if arms is None:
        arms = ARMS if split in ("dev", "test") else ("J",)
    if split not in ("dev", "test") and tuple(arms) != ("J",):
        raise ValueError("risk source must be the deployed J")
    if not arms or len(set(arms)) != len(arms):
        raise ValueError("empty or duplicate arms")
    todo = []
    for g in jobs(split):
        batch = []
        for arm in arms:
            if g.file(arm, step).exists():
                if not resume:
                    raise FileExistsError(g.file(arm, step))
                read(g, arm, step)
            else:
                batch.append(arm)
        if batch:
            todo.append((g, batch, step))
    if not todo:
        return
    started = perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        count = 0
        for j, n in enumerate(pool.map(one, todo), 1):
            count += n
            if j in (1, len(todo)) or j % 5 == 0:
                print(
                    split,
                    step,
                    j,
                    "/",
                    len(todo),
                    count,
                    round(perf_counter() - started, 1),
                    flush=True,
                )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("split", nargs="+", choices=("dev", "risk", "cal", "stream", "test"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--arms", nargs="+", choices=ARMS)
    p.add_argument("--step", type=int, choices=(32, 64, 96), default=96)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    for split in a.split:
        schedule(split, a.workers, a.arms, a.step, a.resume)


if __name__ == "__main__":
    main()
