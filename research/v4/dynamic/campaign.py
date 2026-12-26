"""Run a bounded number of independent single-thread CPU learners."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import argparse
import os

VARIANTS = {
    "joint": dict(),
    "motion": dict(schedule="track"),
    "sense": dict(motion="predict"),
    "geometry": dict(spatial=False),
}
SEEDS = (0, 1, 2, 3, 4)


def worker(args):
    root, kind, seed, steps, engine, resume = args
    from .train import run

    out = root / kind / f"s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    with (
        (out / "progress.txt").open("a", encoding="utf8") as stream,
        redirect_stdout(stream),
    ):
        run(
            out,
            seed=seed,
            updates=steps,
            resume=resume and (out / "state.pt").exists(),
            engine=engine,
            **VARIANTS[kind],
        )
    return kind, seed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--updates", type=int, default=80)
    p.add_argument("--engine", choices=["native", "python", "auto"], default="native")
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--models", nargs="+", choices=tuple(VARIANTS), default=tuple(VARIANTS)
    )
    a = p.parse_args()
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"
    tasks = [
        (a.root, kind, seed, a.updates, a.engine, a.resume)
        for seed in SEEDS
        for kind in a.models
    ]
    with ProcessPoolExecutor(a.workers) as pool:
        for item in pool.map(worker, tasks):
            print("complete", *item, flush=True)


if __name__ == "__main__":
    main()
