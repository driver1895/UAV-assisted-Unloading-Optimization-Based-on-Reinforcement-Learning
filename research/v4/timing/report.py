"""All-mission estimates and crossed uncertainty; lock-track metrics are per reached event."""

import numpy as np
from ..window.score import write
from .confirm import KEYS, LOCK
from .collect import read
from .spec import PANELS, LIMITS, ROOT, RUN, sha, WAIT
from .policy import METHODS


def report():
    cells = []
    pairs = []
    totals = []
    diagnostics = []
    for h in LIMITS:
        points = 0.0
        draws = 0.0
        for p in PANELS:
            with np.load(RUN / "results" / f"{p}_{h}.npz") as f:
                if f["lock"].item() != sha(LOCK):
                    raise ValueError("stale results")
                q = f["points"]
                points += q / len(PANELS)
                draws += f["draws"] / len(PANELS)
                for m, r in zip(METHODS, q):
                    cells.append(
                        dict(condition=h, panel=p, arm=m, **dict(zip(KEYS, r)))
                    )
            b, a = read((p, h), sha(LOCK))
            k = a["front"] >= 0
            for i, w in enumerate(WAIT):
                diagnostics.append(
                    dict(
                        condition=h,
                        panel=p,
                        wait=w,
                        n=len(b["status"]),
                        events=len(k),
                        scored=int(k.sum()),
                        expired=a["expired"][:, i].sum(),
                        valid=(a["post"][:, i, 0] >= 0).mean(),
                        timely=a["ontime"][k, i].mean(),
                        old=a["prior_error"][k].mean(),
                        arrival=a["unlimited"][k, i].mean(),
                        deadline=a["error"][k, i].mean(),
                        success=(a["status"][:, i, 2] == 1).mean(),
                        ignored=(a["status"][:, i, 0] == 1).mean(),
                    )
                )
        for i, m in enumerate(METHODS):
            totals.append(dict(condition=h, arm=m, **dict(zip(KEYS, points[i]))))
            for j, r in enumerate(METHODS):
                if i == j or (
                    m not in ("joint", "geometry", "immediate", "fixed")
                    and r != "geometry"
                ):
                    continue
                lo, hi = np.quantile(draws[i] - draws[j], [0.025, 0.975], axis=1)
                for u, key in enumerate(KEYS):
                    pairs.append(
                        dict(
                            condition=h,
                            arm=m,
                            ref=r,
                            metric=key,
                            delta=points[i, u] - points[j, u],
                            low=lo[u],
                            high=hi[u],
                        )
                    )
    for name, rows in (
        ("summary", totals),
        ("cells", cells),
        ("pairs", pairs),
        ("timing", diagnostics),
    ):
        write(name + ".csv", rows, ROOT)


if __name__ == "__main__":
    report()
