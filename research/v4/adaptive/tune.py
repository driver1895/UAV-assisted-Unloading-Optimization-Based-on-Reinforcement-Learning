"""Choose two strong geometry baselines strictly on the previous source validation set."""

import json
import numpy as np
from ..conditional.spec import store
from ..window.score import write
from ..timing.collect import file, read, build_paths
from ..timing.spec import assignment, part, sha
from ..timing.control import geometry
from ..timing.learn import utility
from ..timing.latency.world import LAGS, simulate
from .world import ROOT, LOCK, check

CHOICE = ROOT / "selection.json"
GRID = ROOT / "validation.csv"


def select(x, targets):
    rows = []
    choice = {}
    r = np.arange(len(x))
    for family in ("static", "dynamic"):
        group = []
        for site in (1.5, 1.8, 2.1, 2.4, 2.7, 3.0, 3.3):
            for margin in range(20, 131, 5):
                vals = []
                for ms in LAGS:
                    t = margin / 100 + (ms / 1000 if family == "dynamic" else 0.0)
                    vals.append(targets[ms][r, geometry(x, site, t)].mean(dtype=float))
                u = float(np.mean(vals))
                group.append((u, site, margin / 100))
                rows.append(
                    dict(
                        family=family,
                        site=site,
                        margin=margin / 100,
                        utility=u,
                        **{f"u{ms}": v for ms, v in zip(LAGS, vals, strict=True)},
                    )
                )
        choice[family] = list(max(group)[1:])
    return rows, choice


def verify():
    d = json.loads(CHOICE.read_text())
    if d["files"] != {p.name: sha(p) for p in (LOCK, file("valid"), GRID)}:
        raise ValueError("invalid source validation")
    return d["geometry"]


def main():
    check()
    if CHOICE.exists():
        return verify()
    _, a = read("valid")
    a = part(a, assignment("valid")["budget"][a["row"]] == 6)
    paths = build_paths("valid", a)
    vals = {}
    for ms in LAGS:
        out = simulate(a, paths, ms)
        vals[ms] = utility(out["status"], out["speed"], out["ticks"], a["work"])
    rows, cfg = select(a["x1"], vals)
    write(GRID.name, rows, ROOT)
    store(
        CHOICE,
        dict(
            files={p.name: sha(p) for p in (LOCK, file("valid"), GRID)},
            geometry=cfg,
            eligible=len(a["row"]),
            budget=6,
        ),
    )
    return verify()


if __name__ == "__main__":
    print(main())
