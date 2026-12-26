"""Fit on the 4.9I training tree, choose on development only, then freeze."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..conditional.spec import store
from ..dynamic.train import atomic
from ..timing.experiment import METRICS
from ..twostep.data import POLICY, file, read
from ..twostep.freeze import freeze
from ..twostep.metrics import NAMES, aggregate
from ..twostep.physics import A
from ..twostep.policy import encode, rule
from ..twostep.world import LAB, SEEDS, sha
from ..window.score import write
from .policy import GeometryFallback, PairedHead, load_models, model_path

ROOT = LAB / "research/results49j"
HERE = Path(__file__).resolve().parent
THRESHOLDS = (0.02, 0.04, 0.08, 0.12)
EPOCHS = 30


def geometric_continuations(tree, cfg):
    x = tree["x2"]
    reached = tree["t2"] >= 0
    late = np.zeros(reached.shape, int)
    late[reached] = rule(x[reached], 1, cfg)
    r, a = np.arange(len(x))[:, None], np.arange(A)[None, :]
    return {
        name: tree[name][r, a, late, cfg[-1]]
        if tree[name].ndim == 4
        else tree[name][r, a, late]
        for name in METRICS
    }


def fit(tree, cfg, output):
    x = torch.from_numpy(encode(tree["x1"], 0))
    successes = (geometric_continuations(tree, cfg)["status"] == 1).astype("i8")
    rows = np.arange(len(x))
    geometry = rule(tree["x1"], 0, cfg)
    y = torch.from_numpy(successes - successes[rows, geometry][:, None] + 1)
    non_geometry = torch.from_numpy(np.arange(A)[None, :] != geometry[:, None])
    for seed in SEEDS:
        torch.manual_seed(49700 + seed)
        model = PairedHead(x.mean(0), x.std(0, unbiased=False).clamp_min(0.03))
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02)
        for epoch in range(EPOCHS):
            if epoch == 22:
                opt.param_groups[0]["lr"] *= 0.25
            for r in torch.randperm(len(x)).split(256):
                mask = non_geometry[r]
                loss = nn.functional.cross_entropy(model(x[r])[mask], y[r][mask])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        path = model_path(output, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic(model.state_dict(), path)


def select(base, tree, cfg, models):
    continuations = geometric_continuations(tree, cfg)
    baseline, candidate, score = GeometryFallback(cfg, models, 0.0).propose(tree["x1"])
    rows = np.arange(len(baseline))
    groups = {}
    changed = {}
    for margin in (None, 0.0, *THRESHOLDS):
        use = np.zeros(len(rows), bool) if margin is None else score > margin
        pick = np.where(use, candidate, baseline)
        v = {key: value.copy() for key, value in base.items()}
        for key, result in continuations.items():
            v[key][tree["row"]] = result[rows, pick]
        groups[margin] = [v]
        changed[margin] = int(use.sum())

    outcome, _ = aggregate(groups, draws=0)
    ref = groups[None][0]["status"] == 1
    complete = continuations["status"] == 1
    exposed = ref[tree["row"]]
    rescue_available = int((~exposed & complete.any(axis=1)).sum())
    loss_available = int((exposed & ~complete.all(axis=1)).sum())
    table = []
    for margin, values in outcome.items():
        point = dict(zip(NAMES, values[0], strict=True))
        delta = dict(zip(NAMES, values[0] - outcome[None][0], strict=True))
        success = groups[margin][0]["status"] == 1
        rescued = int((success & ~ref).sum())
        lost = int((ref & ~success).sum())
        qualifying = (
            margin in THRESHOLDS
            and (rescued - lost) / len(ref) >= 0.002
            and delta["risk"] <= 0.0
            and delta["collision"] <= 0.0
            and abs(delta["shots"]) <= 0.10
            and abs(delta["busy_s"]) <= 0.020
        )
        table.append(
            dict(
                threshold="geometry" if margin is None else margin,
                layouts=len(ref),
                triggered=len(rows),
                changed=changed[margin],
                rescued=rescued,
                lost=lost,
                rescue_available=rescue_available,
                loss_available=loss_available,
                qualifies=qualifying,
                **point,
                **{f"delta_{k}": v for k, v in delta.items()},
            )
        )
    return table


def pick_threshold(output):
    with (output / "development.csv").open(encoding="utf8", newline="") as f:
        eligible = [r for r in csv.DictReader(f) if r["qualifies"] == "True"]
    if not eligible:
        return 0.04, False
    best = max(
        eligible,
        key=lambda r: (
            int(r["rescued"]) - int(r["lost"]),
            -float(r["risk"]),
            float(r["threshold"]),
        ),
    )
    return float(best["threshold"]), True


def sources(output):
    return {
        p.relative_to(LAB).as_posix(): sha(p)
        for p in (
            POLICY,
            file("train"),
            file("valid"),
            ROOT / "protocol.md",
            HERE / "policy.py",
            HERE / "develop.py",
            HERE / "confirm.py",
        )
    } | {
        "development.csv": sha(output / "development.csv"),
        **{
            f"models/{model_path(output, s).name}": sha(model_path(output, s))
            for s in SEEDS
        },
    }


def verify(output):
    cfg = freeze()
    manifest = json.loads((output / "lock.json").read_text(encoding="utf8"))
    if (
        manifest["cfg"] != cfg
        or manifest["threshold"] not in THRESHOLDS
        or type(manifest["dev_pass"]) is not bool
        or (manifest["threshold"], manifest["dev_pass"]) != pick_threshold(output)
        or manifest["sources"] != sources(output)
    ):
        raise ValueError("changed 4.9J development freeze")
    return manifest


def main(output):
    torch.set_num_threads(1)
    if (output / "lock.json").exists():
        print(verify(output))
        return
    cfg = freeze()
    output.mkdir(parents=True, exist_ok=True)
    _, training = read("train")
    fit(training, cfg, output)
    base, validation = read("valid")
    table = select(base, validation, cfg, load_models(output))
    write("development.csv", table, output)
    threshold, passed = pick_threshold(output)
    store(
        output / "lock.json",
        dict(cfg=cfg, threshold=threshold, dev_pass=passed, sources=sources(output)),
    )
    print(f"threshold={threshold:.2f} development_pass={passed}", flush=True)
    verify(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT)
    main(parser.parse_args().output)
