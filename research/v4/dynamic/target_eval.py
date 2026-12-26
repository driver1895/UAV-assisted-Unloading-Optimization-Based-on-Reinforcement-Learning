"""Select a common checkpoint per arm, then lock and evaluate against matched controls."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .campaign import SEEDS
from .evaluate import CombinedPilot, compressed, read_csv
from .height import Correction
from .policy import Pilot, load_model
from .retrain import ARMS, CHECKPOINTS, folder
from .statistics import METRICS, boot, extract, stats
from .study import ROOT
from .target_world import evaluate, modes, population
from .train import write_csv

METHODS = (*ARMS, "frozen", "clone", "legacy", "geometry", "override", "combined")
FIXED = ("M", "frozen", "geometry", "override")
CONTRASTS = (
    ("J", "M"),
    ("J", "S"),
    ("J", "legacy"),
    ("J", "clone"),
    ("J", "combined"),
    ("J", "override"),
    ("M", "frozen"),
    ("M", "geometry"),
    ("S", "clone"),
    ("S", "frozen"),
    ("combined", "M"),
    ("J", "geometry"),
    ("J", "frozen"),
)


def selected(root):
    table = read_csv(root / "target_frozen.csv")
    result = {r["model"]: int(r["epoch"]) for r in table}
    if (
        len(table) != len(ARMS)
        or set(result) != set(ARMS)
        or not set(result.values()) <= set(CHECKPOINTS)
    ):
        raise ValueError("expected one validation-selected epoch per arm")
    return result


@lru_cache(maxsize=36)
def load(path):
    return load_model(path)


def make(root, s, arm, epoch=None):
    if arm == "geometry":
        return Pilot(None, schedule="track", motion="predict")
    d = folder(root, s)
    if arm in ("frozen", "legacy"):
        path = (
            root
            / "models"
            / ("motion" if arm == "frozen" else "joint")
            / f"s{s}"
            / "policy.pt"
        )
    elif arm == "clone":
        path = d / "warm.pt"
    elif arm == "combined":
        ck = selected(root)
        return CombinedPilot(
            {
                "motion": load(d / f"M_{ck['M']}.pt"),
                "sense": load(d / f"S_{ck['S']}.pt"),
            }
        )
    elif arm in (*ARMS, "override"):
        label = "J" if arm == "override" else arm
        step = epoch or selected(root)[label]
        path = d / f"{label}_{step}.pt"
    else:
        raise ValueError(arm)
    return Pilot(load(path), schedule="track" if arm in FIXED else "learned")


def jobs(root, split, engine):
    if split == "dev":
        for t in CHECKPOINTS:
            for arm in ARMS:
                for mode in modes(split):
                    for s in SEEDS:
                        yield root, split, engine, arm, t, mode, s
    else:
        table = selected(root)
        for arm in METHODS:
            for mode in modes(split):
                for s in (-1,) if arm == "geometry" else SEEDS:
                    yield (
                        root,
                        split,
                        engine,
                        arm,
                        table.get("J" if arm == "override" else arm, 0),
                        mode,
                        s,
                    )


def path_for(job):
    root, split, _, arm, t, mode, s = job
    return root / "target_runs" / f"{split}_{arm}_{t}_{mode}_{s}.csv.gz"


def worker(job):
    root, split, engine, arm, t, mode, s = job
    torch.set_num_threads(1)
    cs = population(split)
    corrector = Correction(root / "height.npz")
    rows = []
    for j in range(0, len(cs), 128):
        sample = cs[j : j + 128]
        agent = make(root, s, arm, t)
        result = evaluate(agent, corrector, sample, mode, engine, arm in FIXED)
        for (g, c), r in zip(sample, result):
            assert r["uid"] == c.uid
            rows.append(
                dict(split=split, model=arm, epoch=t, mode=mode, train=s, regime=g, **r)
            )
    compressed(path_for(job), rows)
    return len(rows)


def collect(root, engine, workers, splits, resume):
    (root / "target_runs").mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        for split in splits:
            tasks = list(jobs(root, split, engine))
            if resume:
                tasks = [j for j in tasks if not path_for(j).exists()]
            n = 0
            for i, k in enumerate(pool.map(worker, tasks)):
                n += k
                if i % 15 == 0 or i + 1 == len(tasks):
                    print(split, i + 1, "/", len(tasks), "new flights", n, flush=True)


def results(root, split):
    cs = population(split)
    grid = defaultdict(list)
    for job in jobs(root, split, "native"):
        _, _, _, arm, t, mode, s = job
        raw = read_csv(path_for(job))
        if len(raw) != len(cs) or not all(
            (
                r["split"],
                r["model"],
                r["mode"],
                int(r["train"]),
                r["regime"],
                r["uid"],
                int(r["epoch"]),
            )
            == (split, arm, mode, s, g, c.uid, t)
            for r, (g, c) in zip(raw, cs)
        ):
            raise RuntimeError(f"invalid evaluation archive {path_for(job)}")
        rows = []
        for r in raw:
            events, changed, shift = [
                int(r[k]) for k in ("events", "different", "difference_ms")
            ]
            assert 0 <= changed <= events and (arm not in FIXED or changed == 0)
            assert events == sum(int(r[k]) for k in r if k.startswith("wait_"))
            assert changed * 200 <= shift <= changed * 1200
            rows.append(extract(r) + [events, changed, shift, int(changed > 0)])
        grid[(arm, t) if split == "dev" else (arm, mode)].append(np.asarray(rows))
    return {k: np.stack(v) for k, v in grid.items()}


def score(x):
    ev, chg, offset, any_chg = x[..., -4:].reshape(-1, 4).sum(0)
    return dict(
        **stats(x[..., : len(METRICS)]),
        event_count=int(ev),
        changed_count=int(chg),
        changed_rate=chg / max(ev, 1),
        mean_abs_shift_ms=offset / max(ev, 1),
        changed_flight=any_chg / np.prod(x.shape[:-1]),
    )


def select(root):
    data = results(root, "dev")
    rows = []
    for (arm, t), x in data.items():
        assert x.shape[:2] == (20, 256)
        rows.append(dict(model=arm, epoch=t, flights=5120, **score(x)))
    rows.sort(key=lambda r: (-r["success"], r["unsafe"], r["busy"], r["epoch"]))
    best = [next(r for r in rows if r["model"] == k) for k in ARMS]
    write_csv(root / "target_dev.csv", rows)
    write_csv(root / "target_frozen.csv", best)
    print([(r["model"], r["epoch"], r["success"]) for r in best], flush=True)


def summarize(root):
    summary = []
    seeds = []
    pairs = []
    for split in ("test", "shift"):
        data = results(root, split)
        cs = population(split)
        for group in ("all" if split == "test" else "shift", *modes(split)):
            subset = modes(split) if group in ("all", "shift") else (group,)
            x = {
                k: np.concatenate([data[k, m] for m in subset], axis=1) for k in METHODS
            }
            ids = np.tile([c.seed for g, c in cs], len(subset))
            for k, a in x.items():
                summary.append(
                    dict(
                        mode=group,
                        model=k,
                        conditions=len(ids),
                        seeds=len(a),
                        **score(a),
                    )
                )
                for s, v in enumerate(a):
                    seeds.append(
                        dict(
                            mode=group,
                            model=k,
                            train=-1 if k == "geometry" else s,
                            conditions=len(ids),
                            **score(v),
                        )
                    )
            for left, right in CONTRASTS:
                delta = (x[left] - x[right])[..., : len(METRICS)]
                lo, hi, _ = boot(delta, ids)
                for i, metric in enumerate(METRICS):
                    y = delta[:, :, i]
                    pairs.append(
                        dict(
                            mode=group,
                            model=left,
                            reference=right,
                            metric=metric,
                            delta=y.mean(),
                            low=lo[i],
                            high=hi[i],
                            positive=(y > 0).sum(),
                            negative=(y < 0).sum(),
                            tie=(y == 0).sum(),
                        )
                    )
    for n, values in (("summary", summary), ("seeds", seeds), ("pairs", pairs)):
        write_csv(root / f"target_{n}.csv", values)
    print([(r["model"], r["success"]) for r in summary if r["mode"] == "all"])
    print(pairs[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--engine", choices=("native", "python", "auto"), default="auto")
    p.add_argument("--task", choices=("dev", "test", "summary"), required=True)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if a.task != "summary":
        collect(
            a.out,
            a.engine,
            a.workers,
            ("dev",) if a.task == "dev" else ("test", "shift"),
            a.resume,
        )
    if a.task == "dev":
        select(a.out)
    else:
        summarize(a.out)
