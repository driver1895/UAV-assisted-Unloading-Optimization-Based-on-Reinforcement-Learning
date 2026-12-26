"""Seal development data, fitting code, comparison design and online settings."""

import argparse
import csv
import json
from pathlib import Path

from ..conditional.spec import store
from ..twostep.world import LAB, sha
from .compare import PRIMARY
from .crossfit import ROOT, K, HERE, verify_k, checked

SOURCES = (
    "crossfit",
    "logit",
    "policy",
    "compare",
    "develop",
    "timing",
    "probe",
    "freeze",
    "confirm",
    "report",
)
FITTED = (
    "oof.npz",
    "folds.csv",
    "models.json",
    "budgets.csv",
    "calibration.csv",
    "reliability.csv",
    "development.csv",
    "timing_probe.csv",
)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def selection(output):
    with (output / "development.csv").open(encoding="utf8", newline="") as f:
        grid = list(csv.DictReader(f))
    lookup = {(r["method"], float(r["threshold"]), r["split"]): r for r in grid}
    if len(grid) != len(lookup) or not grid:
        raise ValueError("invalid operating points")
    eligible, chosen = [], []
    for (method, t, split), val in lookup.items():
        if split != "valid" or method in ("summary", "history"):
            continue
        train = lookup[method, t, "train"]
        if (
            int(train["net"]) > 0
            and int(val["net"]) / int(val["layouts"]) >= 0.002
            and float(val["delta_risk"]) <= 0
            and float(val["delta_collision"]) <= 0
            and abs(float(val["delta_shots"])) <= 0.10
            and abs(float(val["delta_busy_s"])) <= 0.020
        ):
            eligible.append((method, t))
        if method == "joint" and int(train["changed"]) == round(
            PRIMARY * int(train["triggers"])
        ):
            chosen.append(t)
    if eligible or len(chosen) != 1:
        raise ValueError("results no longer support the diagnostic selection")
    return dict(
        candidate="joint",
        threshold=chosen[0],
        rate=PRIMARY,
        dev_pass=False,
        history_threshold=0.0,
        cal_history_threshold=0.0,
    )


def verify(output, create=False):
    parent = verify_k(K)
    if parent["selection"]["threshold"] != 0.0:
        raise ValueError("unexpected original threshold")
    files = [
        K / "lock.json",
        ROOT / "development.md",
        ROOT / "protocol.md",
        *(HERE / (k + ".py") for k in SOURCES),
        HERE.parent / "window/score.py",
        HERE.parent / "approach/spec.py",
        HERE.parent / "conditional/spec.py",
    ]
    manifest = dict(
        cfg=parent["cfg"],
        selection=selection(output),
        sources={f.relative_to(LAB).as_posix(): sha(f) for f in files},
        fitted={name: sha(output / name) for name in FITTED},
    )
    path = output / "lock.json"
    if create and not path.exists():
        checked(output)
        store(path, manifest)
    if read(path) != manifest:
        raise ValueError("4.9L frozen inputs or implementation changed")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    print(verify(args.output, create=True)["selection"])
