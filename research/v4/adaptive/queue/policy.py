"""Causal single-flight controllers. No regime or future service parameter at runtime."""

import json
import numpy as np
from ...conditional.spec import store
from ...dynamic.scene import HZ
from ...timing.control import PRE, geometry
from ...timing.learn import utility
from ...window.score import write
from ..policy import PERSISTENCE, scores
from .data import ROOT, CLOCK, LOCK, path, read, sha

ARMS = (
    "static",
    "history",
    "last",
    "original",
    "informed",
    "shared_static",
    "shared_history",
)
LEARNING = ("shared_static", "shared_history")
FILE = ROOT / "choice.json"
GRID = ROOT / "grid.csv"
SERVICE = PRE.index("service_estimate")


def posterior(age):
    """Equal-prior mixture. Four observed transitions after an uninformative first draw."""
    if age.ndim != 2 or age.shape[1] != 5 or not np.isin(age, CLOCK).all():
        raise ValueError("expected five returned durations")
    count = (np.diff(age, axis=1) == 0).sum(1)[:, None]
    stay = PERSISTENCE + (1 - PERSISTENCE) / 3
    likelihood = stay**count * ((1 - PERSISTENCE) / 3) ** (4 - count)
    q = (likelihood @ PERSISTENCE)[:, None] / likelihood.sum(1, keepdims=True)
    return q * (age[:, 4, None] == CLOCK) + (1 - q) / 3


def impute(x, seconds):
    v = x.copy()
    v[:, SERVICE] = seconds
    return v


def learned(x, seed):
    # Same pretrained G network, varying the candidate service time only.
    def get(block):
        return np.stack(
            [scores(impute(block, t / HZ), seed)[:, 0] for t in CLOCK], axis=1
        )

    return np.concatenate([get(x[i : i + 384]) for i in range(0, len(x), 384)])


def decide(arm, x, age, cfg, seed=0, values=None):
    if arm not in ARMS or arm == "informed":
        raise ValueError("only legal pre-service controls can run")
    p = posterior(age)
    if arm in LEARNING:
        v = learned(x, seed) if values is None else values
        if arm == "shared_static":
            p = np.full_like(p, 1 / 3)
        return np.einsum("ij,ijk->ik", p, v, optimize=False).argmax(1)
    if arm == "original":
        return geometry(x, 2.1, 0.70)
    duration = {"static": 0.2, "history": p @ CLOCK / HZ, "last": age[:, 4] / HZ}[arm]
    return geometry(impute(x, duration), *cfg)


def weights(age, regime):
    """Evaluation-only integer masses, divided by 15 for a probability."""
    if regime == "persistent":
        return 1 + 12 * (age[:, 4, None] == CLOCK)
    if regime == "reset":
        return np.full((len(age), 3), 5, int)
    raise ValueError("invalid service law")


def tune():
    _, a = read("dev")
    y = utility(a["status"], a["speed"], a["ticks"], a["work"])
    target = np.einsum("ij,ijk->ik", weights(a["age"], "persistent") / 15, y)
    x = impute(a["x"], 0.2)
    rows = []
    for site in (1.5, 1.8, 2.1, 2.4, 2.7, 3.0, 3.3):
        for margin in range(20, 131, 5):
            j = geometry(x, site, margin / 100)
            rows.append(
                dict(
                    site=site,
                    margin=margin / 100,
                    utility=target[np.arange(len(j)), j].mean(),
                )
            )
    win = max(rows, key=lambda r: (r["utility"], r["site"], r["margin"]))
    if not FILE.exists():
        write(GRID.name, rows, ROOT)
    obj = dict(
        files={p.name: sha(p) for p in (GRID, LOCK, path("dev"))},
        eligible=len(x),
        params=[win["site"], win["margin"]],
    )
    if not FILE.exists():
        store(FILE, obj)
    if json.loads(FILE.read_text()) != obj:
        raise ValueError("dev selection changed")
    return obj["params"]


if __name__ == "__main__":
    print(tune())
