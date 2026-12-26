"""Reconstruct reachable paths and crossed paired mission-level confidence intervals."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import numpy as np
import torch
from ..approach.spec import save
from ..conditional.metrics import Paired, summary, average, paired_rows, KEYS
from ..window.score import write
from .spec import ROOT, SEEDS, RUN, sha
from .holdout import read, file
from .world import PANELS, LIMITS
from .tree import FIELDS
from .options import fixed
from .policy import Policy, select, ARMS
from .deploy import Team
from .freeze import LOCK, check

ARMS_ALL = ("V", "fix", *ARMS, "team")
PAIRS = tuple(("joint", m) for m in ARMS_ALL if m != "joint") + tuple(
    (m, "V")
    for m in (
        "move",
        "sense",
        "ppo",
        "ppo81",
        "team",
        "eight",
        "blind",
        "fix",
        "add",
        "direct",
        "raw",
    )
)
FIXED = ("V", "fix", "team")
FULL = LIMITS[:4]
SCOPES = {
    "mean": (PANELS, FULL),
    "low": (PANELS, FULL[:2]),
    "high": (PANELS, FULL[2:]),
    "source": (PANELS[:3], FULL),
    "transfer": (PANELS[3:], FULL),
    **{p: ((p,), FULL) for p in PANELS},
    **{h: (PANELS, (h,)) for h in LIMITS},
}


@lru_cache(maxsize=80)
def controller(m, s):
    if m == "V":
        return fixed()
    if m == "fix":
        return fixed(*json.loads(LOCK.read_text(encoding="utf8"))["fixed"])
    if m == "team":
        return Team()
    return Policy(m, s)


def act(a, m, s):
    return select(a, controller(m, s))


def selected(a, i, j):
    k = np.arange(len(i)), i, j
    return {name: a[name][k] for name in FIELDS}


def tensor(a, m):
    paths = [act(a, m, s) for s in ((0,) if m in FIXED else SEEDS)]
    pairs = np.stack(paths)
    if m in FIXED:
        pairs = np.repeat(pairs, len(SEEDS), axis=0)
    idx = np.arange(len(a["keys"]))[None, :], pairs[:, 0], pairs[:, 1]
    return {k: a[k][idx][:, :, None] for k in FIELDS}, pairs


def decomposition(a):
    ok = a["status"] == 1
    can = ok.any((1, 2))
    s = ok[:, ::3, ::3].any((1, 2))
    m = ok[:, :3, :3].any((1, 2))
    effect = {}
    for g, v in enumerate((ok[:, :, 0], ok[:, 0, :])):
        k = a["t1"] >= 0 if g == 0 else a["t2"][:, 0] >= 0
        z = v[k].astype(float).reshape(-1, 3, 3)
        d = (
            z
            - z.mean(1, keepdims=True)
            - z.mean(2, keepdims=True)
            + z.mean((1, 2), keepdims=True)
        )
        effect["reached" + str(g + 1)] = int(k.sum())
        effect["nonadditive" + str(g + 1)] = float((abs(d).max((1, 2)) > 1e-6).mean())
    return dict(
        n=len(can),
        V=ok[:, 0, 0].mean(),
        sense=s.mean(),
        move=m.mean(),
        joint=can.mean(),
        required=(can & ~s & ~m).mean(),
        unavoidable=(~can).mean(),
        unique_paths=reachable(a),
        **effect,
    )


def reachable(a):
    first = a["t1"] >= 0
    second = a["t2"] >= 0
    # Missing first observations collapse all nine first actions into one prefix.
    extra = second[first].sum() + second[~first, 0].sum()
    return int(len(first) + 8 * (first.sum() + extra))


def cache(p, h):
    return RUN / "stats" / (p + "_" + h + ".npz")


@lru_cache(maxsize=2)
def bootstrap(n):
    return Paired((len(SEEDS), n, 1))


def identity(p, h):
    return sha(file(p, h)) + sha(LOCK) + sha(__file__)


def worker(job):
    torch.set_num_threads(1)
    p, h = job
    a = read(p, h)
    b = bootstrap(len(a["keys"]))
    t = {}
    d = {}
    choices = {}
    traces = []
    for m in ARMS_ALL:
        x, pair = tensor(a, m)
        choices[m] = pair.astype("i1")
        t[m] = summary(x)
        d[m] = b.values(x)
        for s in (0,) if m in FIXED else SEEDS:
            k = np.arange(len(a["keys"]))
            i, j = pair[s]
            y = {key: v[s] for key, v in x.items()}
            v = summary(y)
            f = a["t1"] >= 0
            g = a["t2"][k, i] >= 0
            traces.append(
                dict(
                    panel=p,
                    budget=h,
                    arm=m,
                    seed="fixed" if m in FIXED else s,
                    **{key: float(v[key]) for key in KEYS},
                    first=int(f.sum()),
                    second=int(g.sum()),
                    sensing=(y["changed"] > 0).mean(),
                    velocity=(y["motion"] > 0).mean(),
                    both=((y["changed"] > 0) & (y["motion"] > 0)).mean(),
                    no_second_hit=(
                        (y["status"][:, 0] == 2) & (y["passed"][:, 0] == 1) & ~g
                    ).mean(),
                    **{
                        f"a{gate + 1}_{c}": int((pick[mask] == c).sum())
                        for gate, (pick, mask) in enumerate(((i, f), (j, g)))
                        for c in range(9)
                    },
                )
            )
    meta = dict(
        traces=traces,
        upper=decomposition(a),
        rows={m: {k: float(t[m][k]) for k in KEYS} for m in ARMS_ALL},
    )
    # The exported tables contain all controller decisions. Bootstrap caches stay in runs.
    save(
        cache(p, h),
        meta=json.dumps(meta),
        stamp=identity(p, h),
        choices=np.stack(list(choices.values())),
        draws=np.stack([np.stack([d[m][k] for k in KEYS]) for m in ARMS_ALL]),
    )
    return job


def ready(p, h):
    if not cache(p, h).is_file():
        return False
    with np.load(cache(p, h), allow_pickle=False) as f:
        return str(f["stamp"]) == identity(p, h)


def collect(workers, partial=False):
    todo = [
        (p, h)
        for h in LIMITS
        for p in PANELS
        if file(p, h).exists() and not ready(p, h)
    ]
    if todo:
        with ProcessPoolExecutor(workers) as pool:
            for j, key in enumerate(pool.map(worker, todo), 1):
                if j % 4 == 0 or j == len(todo):
                    print(j, len(todo), key, flush=True)
    if not partial:
        report()


def interaction(scope, t, d):
    for k in ("success", "risk", "shots", "busy_s"):

        def op(v):
            return v["joint"][k] - v["sense"][k] - v["move"][k] + v["V"][k]

        lo, hi = np.quantile(op(d), [0.025, 0.975])
        yield dict(panel=scope, metric=k, delta=op(t), low=lo, high=hi)


def report():
    means, draws = {}, {}
    traces, upper, pairs, rows, terms = [], [], [], [], []
    for h in LIMITS:
        for p in PANELS:
            if not ready(p, h):
                raise ValueError("incomplete test")
            with np.load(cache(p, h), allow_pickle=False) as f:
                meta = json.loads(str(f["meta"]))
                samples = f["draws"]
                pick = f["choices"]
            traces.extend(meta["traces"])
            upper.append(dict(panel=p, budget=h, **meta["upper"]))
            for m, metrics in meta["rows"].items():
                rows.append(dict(panel=p, budget=h, arm=m, **metrics))
            save(
                ROOT / "choices" / (p + "_" + h + ".npz"),
                arms=np.asarray(ARMS_ALL),
                actions=pick,
                table=sha(file(p, h)),
            )
            for group, (ps, hs) in SCOPES.items():
                if p not in ps or h not in hs:
                    continue
                size = len(ps) * len(hs)
                if group not in means:
                    means[group] = []
                    draws[group] = np.zeros_like(samples)
                means[group].append(meta["rows"])
                draws[group] += samples / size
    sums = []
    for g, q in means.items():
        t = {m: average([c[m] for c in q]) for m in ARMS_ALL}
        d = {
            m: {k: draws[g][j, i] for i, k in enumerate(KEYS)}
            for j, m in enumerate(ARMS_ALL)
        }
        sums.extend(dict(panel=g, arm=m, **t[m]) for m in ARMS_ALL)
        pairs.extend(paired_rows(g, t, d, PAIRS))
        terms.extend(interaction(g, t, d))
    for name, data in (
        ("summary", sums),
        ("cells", rows),
        ("pairs", pairs),
        ("interaction", terms),
        ("behavior", traces),
        ("oracle", upper),
    ):
        write(name + ".csv", data, ROOT)
    for r in pairs:
        if (
            r["panel"] in ("mean", "low")
            and r["arm"] == "joint"
            and r["ref"] in ("V", "blind", "eight", "add", "ppo81")
            and r["metric"] == "success"
        ):
            print(
                r["panel"],
                r["ref"],
                *[round(float(r[k]), 5) for k in ("delta", "low", "high")],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    check()
    collect(a.workers, a.partial)
