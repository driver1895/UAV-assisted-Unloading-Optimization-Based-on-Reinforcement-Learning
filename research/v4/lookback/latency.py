"""Measure single-request early choices on development inputs, excluding the simulator."""

import argparse
import json
from pathlib import Path
from platform import python_version
from time import perf_counter_ns

import numpy as np
import torch

from ..conditional.spec import store
from ..twostep.policy import Agent, rule
from ..twostep.world import sha
from .collect import ROOT
from .develop import development
from .freeze import verify_lock
from .policy import VIEWS, Selector, load, predict, pick

WARMUP = 100
SAMPLES = 1024


def measure():
    torch.set_num_threads(1)
    lock = verify_lock(ROOT)
    cfg = lock["cfg"]
    head = lock["selection"]["head"]
    threshold = lock["selection"]["threshold"]
    _, _, _, x, h = development("valid", cfg)
    if len(x) < SAMPLES + WARMUP:
        raise ValueError("too few validation triggers")
    actors = {"geometry": Agent("geometry", 0, cfg)}
    expected = {"geometry": rule(x, 0, cfg)}
    for view in VIEWS:
        models = load(ROOT, head, view)
        actors[view] = Selector(models, view, cfg, threshold)
        p = predict(models, x, h, view)
        expected[view] = pick(p, expected["geometry"], threshold)

    names = tuple(actors)
    times = {name: np.empty(SAMPLES) for name in names}
    for i in range(WARMUP + SAMPLES):
        observation = x[i : i + 1]
        actors["history"].previous = h[i : i + 1]
        # Rotate execution order so no controller always runs first.
        for j in range(len(names)):
            name = names[(i + j) % len(names)]
            actor = actors[name]
            start = perf_counter_ns()
            choice = actor.choose(observation, 0)
            elapsed = perf_counter_ns() - start
            if choice.shape != (1,) or choice[0] != expected[name][i]:
                raise ValueError(f"batch mismatch for {name} on row {i}")
            if i >= WARMUP:
                times[name][i - WARMUP] = elapsed / 1e6
    return dict(
        lock=sha(ROOT / "lock.json"),
        python=python_version(),
        numpy=np.__version__,
        torch=str(torch.__version__),
        torch_threads=torch.get_num_threads(),
        scope="choose(x, stage=0), one previously prepared validation input",
        warmup_per_arm=WARMUP,
        samples_per_arm=SAMPLES,
        milliseconds={
            name: {
                f"p{pct}": float(np.percentile(samples, pct)) for pct in (50, 95, 99)
            }
            for name, samples in times.items()
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = measure()
    if args.output is not None:
        store(args.output, result)
    print(json.dumps(result, indent=2))
