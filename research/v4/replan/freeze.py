"""Bind policy and evaluation cohort inputs before generating confirmatory flights."""

import json
import torch
from ..decision.freeze import check as parent
from ..conditional.spec import store
from .spec import ROOT, LAB, HERE, sha, SEEDS
from .train import verify, constant
from .safe import CHOICE, choose
from .policy import ARMS, path
from .collect import read, stamp, table
from .samples import file
from .forecast import KINDS, path as forecaster, NSEEDS

LOCK = ROOT / "lock.json"


def sources():
    files = [
        HERE / (k + ".py")
        for k in (
            "__init__",
            "spec",
            "design",
            "control",
            "collect",
            "train",
            "policy",
            "learn",
            "safe",
            "forecast",
            "samples",
            "tree",
            "freeze",
        )
    ]
    files.extend(
        ROOT / k
        for k in (
            "protocol.md",
            "selection.md",
            "selection.json",
            "train.csv",
            "safe_train.csv",
            "valid.csv",
            "forecast_dev.csv",
            "risk_selection.csv",
        )
    )
    files.extend(table(s) for s in ("train", "valid"))
    files.extend(file(s) for s in ("fit", "dev"))
    files.extend(forecaster(m, s) for m in KINDS for s in range(NSEEDS))
    files.extend(path(m, s) for m in ARMS for s in SEEDS)
    return {p.relative_to(LAB).as_posix(): sha(p) for p in files}


def check():
    parent()
    cfg = json.loads(LOCK.read_text(encoding="utf8"))
    if (
        cfg["files"] != sources()
        or cfg["stamp"] != stamp()
        or cfg["risk"] != choose()[1]
    ):
        raise ValueError("study changed after freeze")
    if cfg["fixed"] != constant(read("valid")):
        raise ValueError("invalid constant policy")
    return cfg


def freeze():
    if LOCK.exists():
        raise FileExistsError("already frozen")
    parent()
    selected = json.loads(CHOICE.read_text(encoding="utf8"))
    if selected != choose()[1]:
        raise ValueError("invalid penalty selection")
    for s in SEEDS:
        for m in ARMS:
            verify(m, s)
        p = torch.load(path("safe_ppo", s), map_location="cpu", weights_only=True)[
            "penalty"
        ]
        if p != selected["penalty"]:
            raise ValueError("incorrect matched PPO")
    store(
        LOCK,
        dict(
            files=sources(), stamp=stamp(), fixed=constant(read("valid")), risk=selected
        ),
    )
    print("frozen", len(check()["files"]))


if __name__ == "__main__":
    freeze()
