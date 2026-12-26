"""Paired crossed bootstrap: resample layout clusters and training seeds, not episodes."""

import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from .study import ROOT, suite
from .evaluate import collect_results, SEEDS, SPLITS, CORE, REFERENCES, read_csv
from .train import write_csv

METRICS = (
    "success",
    "unsafe",
    "cost",
    "busy",
    "shots",
    "delivered",
    "useful",
    "first",
    "both",
    "timeout",
    "steps",
    "expired",
)


def extract(r):
    return [float(r[k]) for k in METRICS[:7]] + [
        int(r["passed"]) >= 1,
        int(r["passed"]) == 2,
        r["outcome"] == "timeout",
        int(r["steps"]),
        int(r["expired"]),
    ]


def cubes(rows, cs):
    lookup = defaultdict(dict)
    for r in rows:
        k = (r["model"], int(r["train"]))
        if r["uid"] in lookup[k]:
            raise AssertionError(f"duplicate {k} {r['uid']}")
        lookup[k][r["uid"]] = r
        if not (0 <= int(r["delivered"]) <= int(r["shots"]) <= int(r["budget"])):
            raise AssertionError("quota violation")
        if (
            not np.isclose(
                float(r["busy"]), int(r["delivered"]) * int(r["delay"]) / 1000
            )
            and int(r["jitter"]) == 0
        ):
            if not (
                int(r["shots"]) == int(r["delivered"]) + 1
                and int(r["delivered"]) * int(r["delay"]) / 1000 - 1e-9
                <= float(r["busy"])
                <= int(r["shots"]) * int(r["delay"]) / 1000 + 1e-9
            ):
                raise AssertionError("service/shot accounting")
    arrays = {}
    for arm in (*REFERENCES, *CORE):
        values = []
        for s in SEEDS if arm in CORE else (-1,):
            batch = lookup[arm, s]
            if len(batch) != len(cs):
                raise ValueError(f"incomplete {arm} seed {s}")
            values.append([extract(batch[c.uid]) for c in cs])
        arrays[arm] = np.asarray(values, dtype=float)
    return arrays


def stats(x):
    return dict(zip(METRICS, x.reshape(-1, len(METRICS)).mean(0)))


def boot(delta, clusters, draws=10000, seed=431, *, alpha=0.05):
    """Mean paired differences on all metrics. Axes: train, case, metric."""
    clusters = np.asarray(clusters)
    ids = np.unique(clusters)
    d = np.stack([delta[:, clusters == i].mean(1) for i in ids], axis=1)
    rng = np.random.default_rng(seed)
    m, n = d.shape[:2]
    # Multinomial counts are equivalent to independent iid draws with replacement.
    a = rng.multinomial(m, np.full(m, 1.0 / m), size=draws) / m
    b = rng.multinomial(n, np.full(n, 1.0 / n), size=draws) / n
    values = np.einsum("bt,bl,tlm->bm", a, b, d, optimize=True)
    return np.quantile(values, [alpha / 2, 1 - alpha / 2, 0.95], axis=0)


def contrasts(arrays, clusters, split):
    for name, base in [
        ("joint", "track"),
        ("motion", "track"),
        ("sense", "track"),
        ("joint", "fixed"),
        ("joint", "motion"),
        ("joint", "combined"),
        ("motion", "combined"),
        ("joint", "warm"),
        ("joint", "shuffled"),
        ("joint", "geometry"),
        ("joint", "rule_joint"),
        ("joint", "joint_rule"),
        ("motion", "level"),
        ("track", "linear"),
        ("track", "fixed"),
        ("interaction", "joint - joint_rule - rule_joint + track"),
        ("optimization", "joint - motion - sense + track"),
    ]:
        if name == "interaction":
            delta = (
                arrays["joint"]
                - arrays["joint_rule"]
                - arrays["rule_joint"]
                + arrays["track"]
            )
        elif name == "optimization":
            delta = (
                arrays["joint"] - arrays["motion"] - arrays["sense"] + arrays["track"]
            )
        else:
            delta = arrays[name] - arrays[base]
        lo, hi, upper = boot(delta, clusters)
        for j, k in enumerate(METRICS):
            y = delta[:, :, j]
            yield dict(
                split=split,
                method=name,
                reference=base,
                metric=k,
                delta=float(y.mean()),
                low=lo[j],
                high=hi[j],
                upper95=upper[j],
                positive=int((y > 0).sum()),
                negative=int((y < 0).sum()),
                ties=int((y == 0).sum()),
            )


def navigation(root):
    summary = []
    details = []
    sensitivity = []
    tests = []
    hist = []
    for split in SPLITS:
        cs = suite(split)
        rows = collect_results(root, split)
        arrays = cubes(rows, cs)
        clusters = [c.seed for c in cs]
        tests.extend(contrasts(arrays, clusters, split))
        for arm, x in arrays.items():
            summary.append(
                dict(
                    split=split,
                    model=arm,
                    tasks=len(cs),
                    train_seeds=x.shape[0] if arm in CORE else 0,
                    total=len(cs) * len(x),
                    wins=int(x[:, :, 0].sum()),
                    **stats(x),
                )
            )
            for seed, batch in enumerate(x):
                details.append(
                    dict(
                        split=split,
                        model=arm,
                        train=seed if arm in CORE else -1,
                        tasks=len(cs),
                        wins=int(batch[:, 0].sum()),
                        **stats(batch),
                    )
                )
            for f, d, b in sorted({(c.family, c.delay, c.budget) for c in cs}):
                idx = [
                    i
                    for i, c in enumerate(cs)
                    if (c.family, c.delay, c.budget) == (f, d, b)
                ]
                sensitivity.append(
                    dict(
                        split=split,
                        model=arm,
                        family=f,
                        delay=d,
                        budget=b,
                        tasks=len(idx),
                        **stats(x[:, idx]),
                    )
                )
            plans = [r["plan"] for r in rows if r["model"] == arm]
            text = "".join(plans)
            hist.append(
                dict(
                    split=split,
                    model=arm,
                    decisions=len(text),
                    **{
                        f"ms_{ms}": text.count(str(i))
                        for i, ms in enumerate([0, 200, 400, 600, 900, 1200])
                    },
                )
            )
    for name, table in [
        ("summary", summary),
        ("seeds", details),
        ("contrasts", tests),
        ("conditions", sensitivity),
        ("choices", hist),
    ]:
        write_csv(root / (name + ".csv"), table)


def interventions(root):
    rows = read_csv(root / "anchors.csv")
    branches = read_csv(root / "branches.csv.gz")
    results = []
    for static in (False, True):
        for kind in ("aligned", "total", "blind"):
            selected = [
                r
                for r in rows
                if r["kind"] == kind and (r["family"] == "frozen") == static
            ]
            samples = [r for r in selected if r["eligible"] == "1"]
            raw = [
                r
                for r in branches
                if r["kind"] == kind and (r["family"] == "frozen") == static
            ]
            assert len(raw) == 4 * len(samples)
            for label, filter_key in [
                ("all", None),
                ("delivered", "full"),
                ("equal_busy", "same_busy"),
            ]:
                batch = [
                    s
                    for s in samples
                    if not filter_key or (int(s["full"]) and int(s[filter_key]))
                ]
                n = len(batch)
                if not n:
                    continue

                def total(key):
                    return sum(int(s[key]) for s in batch)

                if kind == "blind" and any(
                    float(s[k]) != 0 for s in samples for k in ("normal", "slow")
                ):
                    raise AssertionError("control leaked")
                # Cluster success/reversal ratios are reported on all eligible anchors.
                by = defaultdict(list)
                for s in batch:
                    by[s["seed"]].append(float(s["reversal"]))
                num = np.array([sum(v) for v in by.values()])
                den = np.array([len(v) for v in by.values()])
                ix = np.random.default_rng(432).integers(len(by), size=(10000, len(by)))
                lo, hi = np.quantile(num[ix].sum(1) / den[ix].sum(1), [0.025, 0.975])
                results.append(
                    dict(
                        domain="static" if static else "dynamic",
                        kind=kind,
                        subset=label,
                        attempted=len(selected),
                        eligible=len(samples),
                        n=n,
                        pairs=total("pairs"),
                        full=total("full"),
                        same_busy=total("same_busy"),
                        same_spend=total("same_spend"),
                        material=total("material"),
                        reversal=total("reversal"),
                        rate=total("reversal") / n,
                        low=lo,
                        high=hi,
                        binary_flip=total("binary_flip"),
                        binary_change=total("binary_change"),
                        avg_abs_I=np.mean(
                            [abs(float(s["interaction"])) for s in batch]
                        ),
                        early_gain=np.mean([float(s["normal"]) for s in batch]),
                        slowed_early_gain=np.mean([float(s["slow"]) for s in batch]),
                        retrospective_gain=np.mean(
                            [float(s["benefit"]) for s in batch]
                        ),
                    )
                )
    write_csv(root / "mechanism.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument(
        "--task", choices=["navigation", "interventions", "all"], default="all"
    )
    args = parser.parse_args()
    if args.task != "interventions":
        navigation(args.out)
    if args.task != "navigation":
        interventions(args.out)
