"""Fixed layout splits. Policies receive observations, never scenario truth."""

from pathlib import Path
import numpy as np
import torch
from .scene import cases
from .env import Fleet
from .policy import Pilot


ROOT = Path(__file__).resolve().parents[2] / "results43"
RULES = (
    "wait0",
    "wait200",
    "wait400",
    "wait600",
    "wait900",
    "wait1200",
    "budget",
    "track",
    "urgent",
    "deadline",
)


def primary(first, n):
    return [
        c
        for budget in (8, 12)
        for c in cases(first, n, ("lift", "sway"), budget=budget)
    ]


def suite(split):
    if split == "tune":
        return primary(2301, 48)
    if split == "main":
        return primary(11001, 96)
    if split == "static":
        return [c for b in (8, 12) for c in cases(11001, 96, ("frozen",), budget=b)]
    if split == "switch":
        return [c for b in (8, 12) for c in cases(12001, 96, ("switch",), budget=b)]
    if split == "jitter":
        return [
            c
            for b in (8, 12)
            for c in cases(13001, 96, ("lift", "sway"), (200,), b, 75)
        ]
    if split == "server":
        # 15 s, one positive service time >=100 ms. This ceiling can never bind.
        return cases(14001, 96, ("lift", "sway"), budget=160)
    raise ValueError(split)


def run_one(cs, p, engine="auto", script=None, log=False, fleet_factory=Fleet):
    e = fleet_factory(cs, engine, p.spatial)
    hist = []
    applied = np.full((e.n, 160), -1, np.int8)
    while (e.status == 0).any():
        o = e.observe()
        override = None if script is None else script[np.arange(e.n), e.decisions]
        d = p.decide(o, override)
        k = np.flatnonzero(o.eligible)
        applied[k, e.decisions[k]] = d.slots[k]
        shot, done = e.step(d.cmd, d.slots)
        if log:
            hist.append((o, d, shot, done))
    return e, applied, hist


def evaluate(
    cs,
    model,
    schedule="learned",
    motion="learned",
    batch=128,
    engine="auto",
    script=None,
    factory=None,
    fleet_factory=Fleet,
):
    rows = []
    plans = []
    for i in range(0, len(cs), batch):
        selected = cs[i : i + batch]
        p = factory() if factory else Pilot(model, schedule, motion)
        e, a, _ = run_one(
            selected,
            p,
            engine,
            None if script is None else script[i : i + batch],
            fleet_factory=fleet_factory,
        )
        rows += e.metrics()
        plans.append(a)
    return rows, np.concatenate(plans)


def summary(rows):
    return {
        k: float(np.mean([r[k] for r in rows]))
        for k in (
            "success",
            "unsafe",
            "cost",
            "busy",
            "delivered",
            "shots",
            "useful",
            "passed",
        )
    }


def select(root=ROOT, engine="auto"):
    from .train import write_csv

    torch.set_num_threads(1)
    root.mkdir(parents=True, exist_ok=True)
    data = []
    for name in RULES:
        rows, _ = evaluate(suite("tune"), None, name, "predict", engine=engine)
        data.append(dict(rule=name, n=len(rows), **summary(rows)))
        print(
            name,
            round(data[-1]["success"] * 100, 2),
            round(data[-1]["busy"], 3),
            flush=True,
        )
    write_csv(root / "tune.csv", data)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument(
        "--engine", choices=["python", "native", "auto"], default="auto"
    )
    args = parser.parse_args()
    select(args.out, args.engine)
