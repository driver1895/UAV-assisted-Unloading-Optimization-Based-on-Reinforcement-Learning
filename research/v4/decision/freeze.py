"""Freeze all control estimators, chosen reference, implementation and study IDs before opening test."""

from pathlib import Path
import json
import numpy as np
from ..conditional.spec import store
from ..window.score import write
from .collect import stamp
from .archive import file, read, pack
from .spec import ROOT, LAB, SEEDS, sha, PREVIOUS
from .policy import ARMS, path
from .learn import utility
from .train import verify, report

LOCK = ROOT / "control_lock.json"
CONFIG = (
    "protocol.md",
    "learning.md",
    "control.md",
    "train.csv",
    "learning_trace.csv",
    "fixed.csv",
)
MODULES = (
    "__init__",
    "spec",
    "options",
    "frontend",
    "tree",
    "archive",
    "collect",
    "preview",
    "policy",
    "learn",
    "train",
    "freeze",
    "world",
    "holdout",
    "deploy",
    "stream",
)


def fixed_choice(a):
    reward = utility(a).mean(0, dtype=float)
    first, second = map(int, np.unravel_index(reward.argmax(), reward.shape))
    return [first, second], reward


def sources():
    paths = [Path(__file__).with_name(s + ".py") for s in MODULES]
    paths.extend(ROOT / name for name in CONFIG)
    paths.extend(file(s) for s in ("train", "dev", "valid", "eight"))
    paths.extend(path(m, s) for m in ARMS for s in SEEDS)
    paths.extend([PREVIOUS / "forecast.pt", PREVIOUS / "lock.json"])
    return {x.relative_to(LAB).as_posix(): sha(x) for x in paths}


def check():
    cfg = json.loads(LOCK.read_text(encoding="utf8"))
    if cfg["source"] != stamp() or cfg["files"] != sources():
        raise ValueError("changed controlled inputs")
    if cfg["fixed"] != fixed_choice(read("valid"))[0]:
        raise ValueError("invalid development selection")
    return cfg


def freeze():
    if LOCK.exists():
        raise FileExistsError("controls already frozen")
    for s in ("train", "dev", "valid", "eight"):
        pack(s)
        read(s)
    for m in ARMS:
        for s in SEEDS:
            verify(m, s)
    report()
    a = read("valid")
    fixed, q = fixed_choice(a)
    rows = []
    for i, j in np.ndindex(q.shape):
        rows.append(
            dict(
                first=i,
                second=j,
                utility=q[i, j],
                success=(a["status"][:, i, j] == 1).mean(),
                shots=a["shots"][:, i, j].mean(),
                chosen=[i, j] == fixed,
            )
        )
    write("fixed.csv", rows, ROOT)
    store(
        LOCK,
        dict(
            schema="aeronav49e-control-v1", fixed=fixed, source=stamp(), files=sources()
        ),
    )
    print("locked", len(check()["files"]), "inputs, fixed", fixed)


if __name__ == "__main__":
    freeze()
