"""Locked paired comparisons and session-wise resampling. No holdout model selection."""

import json
import numpy as np
from ..approach.spec import save
from ..conditional.cost import severity
from ..conditional.spec import store, ALPHA, WEIGHT
from ..dynamic.scene import HZ
from ..timing.spec import WAIT, SEEDS
from ..timing.latency.study import check as parent
from ..window.score import write
from .world import (
    check,
    read,
    streams,
    design,
    SESSIONS,
    BLOCK,
    HERE,
    ROOT,
    TABLE,
    LOCK as BASE,
    sha,
)
from .tune import CHOICE, verify
from .policy import MS, ARMS, LEARNED
from .replay import rollout, cache_scores

LOCK = ROOT / "lock.json"
SLOTS = ROOT / "choices.npz"
PAIRS = (
    ("mixture", "uniform"),
    ("mixture", "static"),
    ("mixture", "latest"),
    ("mixture", "ema"),
    ("mixture", "mixture_geo"),
    ("known", "mixture"),
    ("known", "uniform"),
    ("known_geo", "static"),
    ("mixture_geo", "static"),
    ("mixture_geo", "mean_geo"),
    ("latest", "uniform"),
    ("ema", "uniform"),
    ("static", "blind"),
    ("uniform", "static"),
    ("known", "known_geo"),
)


def freeze(create=False):
    check()
    cfg = {**verify(), "blind": parent()["geometry"]}
    files = [
        CHOICE,
        BASE,
        TABLE,
        *[HERE / f"{s}.py" for s in ("policy", "replay", "tune", "evaluate")],
    ]
    info = dict(files={p.name: sha(p) for p in files}, cfg=cfg, seed=list(SEEDS))
    if create and not LOCK.exists():
        store(LOCK, info)
    if info != json.loads(LOCK.read_text()):
        raise ValueError("holdout method changed")
    return cfg


def summarize(v, log, lag):
    st = v["status"]
    c = severity(st, v["speed"])
    k = int(c.shape[1] * ALPHA)
    if k != c.shape[1] * ALPHA:
        raise ValueError("nonintegral tail count")
    tail = np.sort(c, axis=1)[:, -k:].mean(1)
    cost = c.mean(1)
    e = log["slot"] >= 0
    exact = log["used"] >= 0
    censored = (log["ready"] >= 0) & ~exact
    brier = np.square(log["p"] - np.eye(3)[lag]).sum(2)
    metrics = dict(
        success=(st == 1).mean(1),
        risk=(1 - WEIGHT) * cost + WEIGHT * tail,
        shots=v["shots"].mean(1),
        busy_s=v["work"].mean(1) / HZ,
        collision=(st == 2).mean(1),
        boundary=(st == 3).mean(1),
        timeout=(st == 4).mean(1),
        severity=cost,
        cvar=tail,
        brier=brier.mean(1),
    )
    diag = dict(
        events=int(e.sum()),
        successes=int((st == 1).sum()),
        eligible_success=(st[e] == 1).mean(),
        wait_ms=1000 * WAIT[log["slot"][e]].mean(),
        received=int(exact.sum()),
        censored=int(censored.sum()),
        missing=int((e & ~exact & ~censored).sum()),
        brier_at_decision=brier[e].mean(),
    )
    return metrics, diag


def phases(v, log, lag):
    t = np.arange(lag.shape[1])
    change = np.diff(lag, axis=1) != 0
    starts = np.concatenate([np.ones_like(lag[:, :1], bool), change], 1)
    last = np.maximum.accumulate(starts * t, axis=1)
    age = t - last
    eligible = log["slot"] >= 0
    brier = np.square(log["p"] - np.eye(3)[lag]).sum(2)
    masks = {
        "initial": last == 0,
        "switch": (last > 0) & (age == 0),
        "after_1_3": (last > 0) & (age >= 1) & (age <= 3),
        "after_4_plus": (last > 0) & (age >= 4),
        **{str(ms): lag == i for i, ms in enumerate(MS)},
    }
    for phase, m in masks.items():
        sel = m & eligible
        if not sel.any():
            continue
        yield dict(
            phase=phase,
            n=int(m.sum()),
            eligible=int(sel.sum()),
            success=(v["status"][m] == 1).mean(),
            brier=brier[sel].mean(),
            wait_ms=1000 * WAIT[log["slot"][sel]].mean(),
        )


def bootstrap(n, k, draws=10000):
    """Synchronize session and model draws across arms and environmental regimes."""
    rng = np.random.default_rng(49503)
    group = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    seed = rng.multinomial(k, np.full(k, 1 / k), size=draws)
    return (seed[:, :, None] * group[:, None, :]).reshape(draws, -1).astype(float) / (
        n * k
    )


def paired(samples, slots):
    weights = bootstrap(SESSIONS, len(SEEDS))
    rows = []
    diffs = {}
    for regime in streams():
        for arm, ref in PAIRS:
            a = samples[regime, arm]
            b = samples[regime, ref]
            e = slots[regime, arm] >= 0
            changes = (slots[regime, arm] != slots[regime, ref])[e]
            diffs[regime, arm, ref] = {k: a[k] - b[k] for k in a}
            diffs[regime, arm, ref]["changed"] = changes.mean()
    diff = diffs["persistent", "mixture", "uniform"]
    ctl = diffs["shuffled", "mixture", "uniform"]
    diffs["persistent_minus_shuffled", "mixture", "uniform"] = {
        k: d - ctl[k] for k, d in diff.items()
    }
    for (regime, arm, ref), d in diffs.items():
        row = dict(regime=regime, arm=arm, ref=ref, changed=d["changed"])
        vals = np.stack([d[k].ravel() for k in d if k != "changed"], axis=1)
        bounds = np.quantile(weights @ vals, [0.025, 0.975], axis=0)
        for j, name in enumerate(k for k in d if k != "changed"):
            row[name] = vals[:, j].mean()
            row[name + "_lo"], row[name + "_hi"] = bounds[:, j]
        row["gate"] = bool(
            row["success_lo"] > 0
            and row["risk_hi"] < 0
            and row["shots_lo"] >= -0.1
            and row["shots_hi"] <= 0.1
            and row["busy_s_lo"] >= -0.02
            and row["busy_s_hi"] <= 0.02
        )
        if regime.endswith("_shuffled"):
            row["gate"] = bool(row["success_lo"] > 0)
        rows.append(row)
    return rows


def main():
    cfg = freeze(create=True)
    b, a = read()
    loads = streams()
    s = design()
    slots = {}
    samples = {}
    by_seed = []
    subtotals = []
    traces = []
    summary = []
    for seed in SEEDS:
        cache = cache_scores(a["x1"], seed)
        for regime, lag in loads.items():
            for arm in ARMS:
                if arm not in LEARNED and seed:
                    continue
                v, log = rollout(
                    b, a, lag, arm, cfg, seed, cache if arm in LEARNED else None
                )
                m, d = summarize(v, log, lag)
                key = regime, arm
                slots.setdefault(key, []).append(log["slot"])
                samples.setdefault(key, []).append((m, d))
                by_seed.append(
                    dict(
                        regime=regime,
                        arm=arm,
                        seed=seed,
                        **{k: c.mean() for k, c in m.items()},
                        **d,
                    )
                )
                for cell in phases(v, log, lag):
                    subtotals.append(dict(regime=regime, arm=arm, seed=seed, **cell))
                if seed == 0:
                    for t in range(BLOCK):
                        traces.append(
                            dict(
                                regime=regime,
                                arm=arm,
                                t=t,
                                key=s["keys"][t],
                                panel=s["panels"][t],
                                actual_ms=MS[lag[0, t]],
                                **{
                                    f"p{ms}": p
                                    for ms, p in zip(MS, log["p"][0, t], strict=True)
                                },
                                slot=log["slot"][0, t],
                                ready=log["ready"][0, t],
                                used=log["used"][0, t],
                                end=v["ticks"][0, t],
                                status=v["status"][0, t],
                            )
                        )
        print("seed", seed, "ok", flush=True)
    for key, rows in samples.items():
        m, d = zip(*rows, strict=True)

        def expand(x):
            return np.broadcast_to(np.stack(x), (len(SEEDS), SESSIONS, *x[0].shape[1:]))

        slots[key] = expand(slots[key])
        samples[key] = {k: expand([r[k] for r in m]) for k in m[0]}
        summary.append(
            dict(
                regime=key[0],
                arm=key[1],
                **{k: x.mean() for k, x in samples[key].items()},
                **{k: np.mean([v[k] for v in d]) for k in d[0]},
            )
        )
    pairs = paired(samples, slots)
    save(
        SLOTS,
        tag=sha(LOCK),
        arms=np.array(ARMS),
        regimes=np.array(list(loads)),
        lags=np.stack(list(loads.values())),
        slot=np.stack([[slots[k, arm] for arm in ARMS] for k in loads]),
    )
    for name, rows in (
        ("summary", summary),
        ("pairs", pairs),
        ("seeds", by_seed),
        ("segments", subtotals),
        ("first_session", traces),
    ):
        write(name + ".csv", rows, ROOT)
    print("sessions", SESSIONS, "length", BLOCK, "pairs", len(pairs), flush=True)


if __name__ == "__main__":
    main()
