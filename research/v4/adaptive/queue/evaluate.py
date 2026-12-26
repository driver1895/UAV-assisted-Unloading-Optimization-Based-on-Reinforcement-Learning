"""Expected mission returns under paired three-way final-request interventions."""

import json
import numpy as np
from ...approach.spec import save
from ...conditional.cost import severity
from ...conditional.spec import store
from ...dynamic.scene import HZ
from ...timing.control import geometry
from ...timing.spec import WAIT, SEEDS
from ...window.score import write
from .data import ROOT, HERE, LOCK as BASE, path, read, check, CLOCK, design, sha
from .policy import (
    ARMS,
    LEARNING,
    decide,
    learned,
    tune,
    impute,
    weights,
    posterior,
    FILE,
)
from .background import load, FILE as EXTRA
from .bootstrap import Distribution, evaluate, METRICS

LOCK = ROOT / "lock.json"
SLOTS = ROOT / "choices.npz"
SCENARIOS = ("persistent", "reset", "expanded")
PAIRS = (
    ("history", "static"),
    ("history", "last"),
    ("last", "static"),
    ("informed", "static"),
    ("history", "original"),
    ("shared_history", "shared_static"),
    ("shared_history", "history"),
)


def freeze(create=False):
    check()
    cfg = tune()
    files = [
        BASE,
        FILE,
        path("test"),
        EXTRA,
        ROOT / "coverage.md",
        *[HERE / f"{s}.py" for s in ("policy", "bootstrap", "background", "evaluate")],
    ]
    info = dict(params=cfg, files={p.name: sha(p) for p in files})
    if create and not LOCK.exists():
        store(LOCK, info)
    if json.loads(LOCK.read_text()) != info:
        raise ValueError("queue evaluation changed")
    return cfg


def choose_all(a, cfg):
    x = a["x"]
    slots = {}
    for arm in ARMS:
        if arm == "informed":
            slots[arm] = np.stack(
                [geometry(impute(x, t / HZ), *cfg) for t in CLOCK], axis=1
            )[None]
        elif arm not in LEARNING:
            j = decide(arm, x, a["age"], cfg)
            slots[arm] = np.broadcast_to(j[None, :, None], (1, len(j), 3))
    for seed in SEEDS:
        v = learned(x, seed)
        for arm in LEARNING:
            j = decide(arm, x, a["age"], cfg, seed, v)
            slots.setdefault(arm, []).append(np.broadcast_to(j[:, None], (len(j), 3)))
    return {arm: np.array(slots[arm], dtype=np.int8) for arm in ARMS}


def outcome(b, a, plan, background=None):
    size = len(plan), len(b["status"]), 3

    def pick(key):
        return a[key][np.arange(len(a["row"]))[:, None], np.arange(3), plan]

    r = a["row"]
    v = {k: np.broadcast_to(b[k][None, :, None], size).copy() for k in b}
    if background is not None:
        ids, d = background
        for k in v:
            v[k][:, ids] = d[k]
    for k in ("status", "speed", "ticks", "passed"):
        v[k][:, r] = pick(k)
    v["shots"][:, r] = 5 + (pick("at") >= 0)
    v["delivered"][:, r] = 5 + (pick("received") >= 0)
    v["work"][:, r] = a["pre"][:, None] + pick("work")
    if np.any(v["work"] > v["ticks"]) or not np.isin(v["status"], [1, 2]).all():
        raise ValueError(
            "non-gate termination or invalid work; report endpoints separately"
        )
    return v


def metrics(v):
    return dict(
        success=v["status"] == 1,
        shots=v["shots"],
        busy_s=v["work"] / HZ,
        severity=severity(v["status"], v["speed"]),
    )


def compare(results):
    rows = []
    for scenario in SCENARIOS:
        for arm, ref in PAIRS:
            if scenario == "expanded" and arm != "history":
                continue
            x = results[scenario, arm] - results[scenario, ref]
            low, high = np.quantile(x[1:], [0.025, 0.975], axis=0)
            row = dict(scenario=scenario, arm=arm, ref=ref)
            for h, k in enumerate(METRICS):
                row[k] = x[0, h]
                row[k + "_lo"], row[k + "_hi"] = low[h], high[h]
            row["gate"] = bool(
                row["success_lo"] > 0
                and row["risk_hi"] < 0
                and row["shots_lo"] >= -0.1
                and row["shots_hi"] <= 0.1
                and row["busy_s_lo"] >= -0.02
                and row["busy_s_hi"] <= 0.02
            )
            rows.append(row)
    return rows


def main():
    cfg = freeze(create=True)
    b, a = read("test")
    extra = load(b, a)
    slots = choose_all(a, cfg)
    save(SLOTS, tag=sha(LOCK), row=a["row"], **slots)
    dist = {}
    changes = []
    forecasts = []
    potential = []
    r = a["row"]
    n = len(b["status"])
    s = design("test")
    p = posterior(a["age"])
    ok = a["status"] == 1
    for scenario in SCENARIOS:
        mass = weights(
            s["plan"][:, :5], "reset" if scenario == "reset" else "persistent"
        )
        prob = mass[r] / 15
        background = extra if scenario == "expanded" else None
        base = metrics(outcome(b, a, slots["static"], background))["success"]

        def expected(x):
            return (x * prob).sum(axis=-1).mean()

        potential.append(
            dict(
                scenario=scenario,
                n=n,
                eligible=len(r),
                outside_six=len(extra[0]),
                service_sensitive=int(np.any(ok != ok[:, :1, :], axis=(1, 2)).sum()),
                schedule_sensitive=expected(ok.any(2) != ok.all(2)),
                informed_upper=expected(ok.any(2)),
                static=expected(base[:, r]),
                possible_gain=expected(ok.any(2) & ~base[:, r]) * len(r) / n,
                pre_service_upper=(ok * prob[:, :, None]).sum(1).max(1).mean(),
            )
        )
        for method, pred in (
            ("static", np.full_like(p, 1 / 3)),
            ("history", p),
            ("last", (a["age"][:, 4, None] == CLOCK).astype(float)),
        ):
            brier = (1 + np.square(pred).sum(1) - 2 * (pred * prob).sum(1)).mean()
            error = expected(abs((pred @ CLOCK)[:, None] - CLOCK)) * 1000 / HZ
            forecasts.append(
                dict(scenario=scenario, method=method, brier=brier, mae_ms=error)
            )
        for arm, j in slots.items():
            if scenario == "expanded" and arm not in (
                "history",
                "static",
                "last",
                "original",
            ):
                continue
            v = metrics(outcome(b, a, j, background))
            dist[scenario, arm] = Distribution(v, mass)
            success = v["success"][:, r]
            changes.append(
                dict(
                    scenario=scenario,
                    arm=arm,
                    eligible=len(r),
                    success=expected(success),
                    wait_ms=1000 * expected(WAIT[j]),
                    changed=expected(j != slots["static"]),
                    gained=expected(success & ~base[:, r]) * len(r),
                    lost=expected(~success & base[:, r]) * len(r),
                )
            )
    print("scored", n, len(r), flush=True)
    result = evaluate(dist)
    for arm in ("history", "last", "original"):

        def delta(regime):
            return result[regime, arm][:, 0] - result[regime, "static"][:, 0]

        np.testing.assert_allclose(
            delta("expanded"), delta("persistent"), atol=1e-12, rtol=0
        )
    rows = [
        dict(scenario=k[0], arm=k[1], **dict(zip(METRICS, v[0], strict=True)))
        for k, v in result.items()
    ]
    pairs = compare(result)
    for name, data in (
        ("summary", rows),
        ("pairs", pairs),
        ("changes", changes),
        ("forecast", forecasts),
        ("opportunity", potential),
    ):
        write(name + ".csv", data, ROOT)
    print("paired", len(pairs), flush=True)


if __name__ == "__main__":
    main()
