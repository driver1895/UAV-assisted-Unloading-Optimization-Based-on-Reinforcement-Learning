"""Seal the study implementation, development inputs and derived selection before flight."""

import argparse
import json
from pathlib import Path

from ..conditional.spec import store
from ..twostep.world import LAB, sha
from ..uplift.develop import ROOT as J, verify
from .collect import ROOT, HERE
from .develop import selection
from .policy import HEADS, VIEWS, path

SOURCES = (
    "records",
    "branches",
    "collect",
    "diagnose",
    "repeat",
    "policy",
    "evaluate",
    "develop",
    "freeze",
    "confirm",
    "report",
)


def verify_lock(output, create=False):
    j = verify(J)
    selected = selection(output)
    if selected != json.loads((output / "selection.json").read_text(encoding="utf8")):
        raise ValueError("selection disagrees with the development table")
    shared = [
        J / "lock.json",
        ROOT / "protocol.md",
        ROOT / "diagnostics.md",
        ROOT / "repeat.md",
        ROOT / "train.npz",
        ROOT / "valid.npz",
        ROOT / "j_ranking.csv",
        ROOT / "ambiguity.json",
        ROOT / "repeated.npz",
        ROOT / "repeated.csv",
        *(HERE / f"{name}.py" for name in SOURCES),
        *(
            HERE.parent / name
            for name in (
                "timing/control.py",
                "decision/options.py",
                "joint/memory.py",
                "replan/control.py",
                "replan/forecast.py",
                "dynamic/env.py",
                "dynamic/vision.py",
                "conditional/cost.py",
                "braking/safety.py",
                "replan/tree.py",
                "decision/tree.py",
            )
        ),
    ]
    fitted = [
        output / "selection.json",
        output / "development.csv",
        *(path(output, h, v) for h in HEADS for v in VIEWS),
    ]
    info = dict(
        selection=selected,
        cfg=j["cfg"],
        j_threshold=j["threshold"],
        sources={p.relative_to(LAB).as_posix(): sha(p) for p in shared},
        fitted={p.relative_to(output).as_posix(): sha(p) for p in fitted},
    )
    lock = output / "lock.json"
    if create and not lock.exists():
        store(lock, info)
    if json.loads(lock.read_text(encoding="utf8")) != info:
        raise ValueError("the 4.9K frozen study has changed")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    print(verify_lock(args.output, create=True)["selection"])
