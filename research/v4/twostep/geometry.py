"""Choose the two-stage geometry on independent validation layouts only."""

import numpy as np
from ..conditional.spec import store
from ..window.score import write
from ..timing.control import geometry
from ..timing.learn import utility
from .world import ROOT, sha
from .data import read, file
from .policy import early

CONFIG = ROOT / "geometry.json"


def target(a):
    return utility(a["status"], a["speed"], a["ticks"], a["work"][..., None])


def sweep(a):
    z = target(a)
    r = np.arange(len(z))
    rows = []
    for site in (2.0, 2.4, 2.8, 3.2, 3.6, 4.0, 4.4, 4.8):
        for speed in range(3):
            j = early(a["x1"], site, speed)
            obs = a["x2"][r, j]
            for d in (1.5, 1.8, 2.1, 2.4, 2.7, 3.0, 3.3):
                for h in (0.3, 0.5, 0.7, 0.9):
                    k = geometry(obs, d, h)
                    v = z[r, j, k].mean(0, dtype=float)
                    for gain, y in enumerate(v):
                        rows.append(
                            dict(
                                site=site,
                                speed=speed,
                                d=d,
                                margin=h,
                                gain=gain,
                                utility=float(y),
                            )
                        )
    best = max(
        rows, key=lambda r: (r["utility"], -abs(r["gain"] - 4), -abs(r["speed"] - 1))
    )
    return rows, [best[k] for k in ("site", "speed", "d", "margin", "gain")]


def main():
    if CONFIG.exists():
        raise FileExistsError("geometry already selected")
    _, a = read("valid")
    rows, cfg = sweep(a)
    write("grid.csv", rows, ROOT)
    store(CONFIG, dict(cfg=cfg, valid=sha(file("valid")), eligible=len(a["row"])))
    print("geometry", cfg, len(rows))


if __name__ == "__main__":
    main()
