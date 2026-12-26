"""Check all fitted weights and evaluation code before any unseen layout is acquired."""

import json
import torch
from ..conditional.spec import store
from .world import ROOT, HERE, SEEDS, sha
from .data import POLICY, check, file, LOCK
from .policy import file as model, LEARNED
from .geometry import CONFIG
from .train import identity


def freeze(create=False):
    check()
    src = identity()
    cfg = json.loads(CONFIG.read_text())
    if cfg["valid"] != sha(file("valid")):
        raise ValueError("unmatched development data")
    files = [
        LOCK,
        CONFIG,
        file("valid"),
        ROOT / "selection.md",
        ROOT / "train.csv",
        ROOT / "grid.csv",
    ]
    files.extend(
        HERE / (k + ".py")
        for k in (
            "train",
            "policy",
            "execute",
            "live",
            "metrics",
            "study",
            "freeze",
            "late",
            "geometry",
        )
    )
    for kind in LEARNED:
        for s in SEEDS:
            path = model(kind, s)
            d = torch.load(path, map_location="cpu", weights_only=True)
            if (
                d["kind"] != kind
                or d["seed"] != s
                or d["sources"] != src
                or len(d["states"]) != 3
            ):
                raise ValueError("invalid fitted model")
            files.append(path)
    info = dict(sources=src, files={p.name: sha(p) for p in files}, cfg=cfg["cfg"])
    if create and not POLICY.exists():
        store(POLICY, info)
    if json.loads(POLICY.read_text()) != info:
        raise ValueError("changed controller or evaluation")
    return info["cfg"]


if __name__ == "__main__":
    print(freeze(create=True))
