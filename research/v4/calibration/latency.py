"""Time individual early choices on development data, with a batch-equivalence check."""

import argparse
import json
from pathlib import Path
from platform import python_version
from time import perf_counter_ns

import numpy as np
import torch

from ..conditional.spec import store
from ..lookback.develop import development
from ..twostep.policy import rule
from ..twostep.world import sha
from .confirm import ARMS, limit, pilot
from .freeze import ROOT, verify, read
from .policy import models, probabilities, propose

WARMUP = 100
SAMPLES = 1024


def run():
    torch.set_num_threads(1)
    lock = verify(ROOT)
    cfg = lock["cfg"]
    nets = models()
    fitted = read(ROOT / "models.json")
    _, _, _, x, h = development("valid", cfg)
    g = rule(x, 0, cfg)
    proposed = propose(fitted, probabilities(nets, x, h), g, x, h)
    expected = {"geometry": g}
    actors = {}
    for arm in ARMS:
        actors[arm] = pilot(1, arm, lock, nets, fitted).agent
        if arm != "geometry":
            expected[arm] = proposed[arm].choose(g, limit(arm, lock))
    readings = {a: np.zeros(SAMPLES) for a in ARMS}
    for i in range(WARMUP + SAMPLES):
        row = x[i : i + 1]
        for j in range(len(ARMS)):
            arm = ARMS[(i + j) % len(ARMS)]
            actor = actors[arm]
            if arm in ("history", "cal_history", "joint"):
                actor.previous = h[i : i + 1]
            t = perf_counter_ns()
            result = actor.choose(row, 0)
            ns = perf_counter_ns() - t
            if result.shape != (1,) or result[0] != expected[arm][i]:
                raise ValueError(f"decision mismatch for {arm} at {i}")
            if i >= WARMUP:
                readings[arm][i - WARMUP] = ns / 1e6
    return dict(
        lock=sha(ROOT / "lock.json"),
        python=python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        torch_threads=torch.get_num_threads(),
        scope="choose(x, stage=0) from one prepared development record",
        warmup_per_arm=WARMUP,
        samples_per_arm=SAMPLES,
        milliseconds={
            key: {f"p{q}": float(np.percentile(v, q)) for q in (50, 95, 99)}
            for key, v in readings.items()
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run()
    if args.output is not None:
        store(args.output, result)
    print(json.dumps(result, indent=2))
