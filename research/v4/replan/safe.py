"""Secondary safety training. The penalty choice is determined entirely by development data."""

import csv
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from ..dynamic.train import atomic
from ..conditional.spec import store
from ..window.score import write
from .spec import ROOT, SEEDS
from .policy import PENALTY, path
from .learn import sampled
from .train import verify, tag, data

CHOICE = ROOT / "selection.json"


def choose():
    with (ROOT / "valid.csv").open() as f:
        rows = {(r["arm"], r["condition"]): r for r in csv.DictReader(f)}
    decisions = []
    for arm, penalty in PENALTY.items():

        def diffs(key):
            return [
                float(rows[arm, c][key]) - float(rows["hold", c][key])
                for c in ("cut", "stable")
            ]

        margin = min(diffs("success"))
        late = max(diffs("timeout"))
        cost = max(diffs("risk"))
        eligible = margin > -0.01 and late <= 0.0025
        decisions.append(
            dict(
                arm=arm,
                penalty=penalty,
                pass_dev=eligible and cost < 0,
                eligible=eligible,
                min_success=margin,
                mean_success=float(np.mean(diffs("success"))),
                max_timeout=late,
                max_cost=cost,
            )
        )
    valid = [r for r in decisions if r["pass_dev"]]
    candidates = [r for r in decisions if r["eligible"]] or decisions
    if valid:
        best = max(valid, key=lambda r: r["mean_success"])
    else:
        best = min(candidates, key=lambda r: r["max_cost"])
    return decisions, best


def worker(job):
    s, penalty = job
    torch.set_num_threads(1)

    def emit(arm, d):
        if arm == "ppo81":
            atomic(
                dict(arm="safe_ppo", seed=s, tag=tag(), penalty=penalty, **d),
                path("safe_ppo", s),
            )

    sampled(data(), s, emit, penalty)
    return dict(seed=s, penalty=penalty, **verify("safe_ppo", s))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    if (ROOT / "lock.json").exists():
        raise FileExistsError("study frozen")
    rows, best = choose()
    write("risk_selection.csv", rows, ROOT)
    store(CHOICE, best)
    print(best, flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(worker, [(s, best["penalty"]) for s in SEEDS]))
    write("safe_train.csv", rows, ROOT)
