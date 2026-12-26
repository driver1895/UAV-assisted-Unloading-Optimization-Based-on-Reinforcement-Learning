"""Counterfactual opportunity, realized rescues, exact legacy benchmark and live parity."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from ..window.score import write
from .world import design, part, ROOT, environment, sha
from .data import read, POLICY, file
from .study import ceiling
from .execute import apply, act
from .metrics import aggregate, NAMES, interval
from .freeze import freeze
from .live import fly
from . import late, reference

CHECKS = (
    ("parent", 0),
    ("late", 0),
    ("geometry", 0),
    ("cf", 0),
    ("cf", 4),
    ("ppo", 0),
    ("ppo", 4),
    ("motion", 0),
    ("sense", 0),
    ("no_revision", 0),
    ("no_speed", 0),
    ("no_gain", 0),
)


def paths(split, a):
    with np.load(ROOT / (split + "_choices.npz"), allow_pickle=False) as d:
        if d["source"].item() != sha(file(split)) or d["lock"].item() != sha(POLICY):
            raise ValueError("wrong study")
        np.testing.assert_array_equal(d["row"], a["row"])
        return {k: d[k] for k in d.files if k not in ("source", "lock", "row")}


def replay(job):
    torch.set_num_threads(1)
    split, idx, cfg, arms = job
    s = design(split)
    b, a = read(split)
    expected = paths(split, a)
    k = np.flatnonzero(np.isin(a["row"], idx))
    a = part(a, k)
    a["row"] = np.searchsorted(idx, a["row"])
    b = part(b, idx)
    e = environment(part(s, idx))
    out = []
    for arm, seed in arms:
        live, pilot = fly(e.take(np.arange(e.n)), arm, seed, cfg)
        if arm == "parent":
            ref = b
        elif arm == "late":
            ref = part(late.read(split), idx)
        else:
            ref, j, t = act(b, a, arm, seed, cfg)
            np.testing.assert_array_equal(j, expected[arm][seed, k])
            np.testing.assert_array_equal(
                np.flatnonzero(pilot.choice[:, 0] >= 0), a["row"]
            )
            np.testing.assert_array_equal(pilot.choice[a["row"]], j)
            np.testing.assert_array_equal(pilot.times[a["row"]], t)
        for key, y in live.items():
            np.testing.assert_allclose(
                y,
                ref[key],
                rtol=0,
                atol=1e-9 if key == "speed" else 0,
                err_msg=str((split, arm, key)),
            )
        out.append(
            dict(
                split=split,
                arm=arm,
                seed=seed,
                n=len(idx),
                events=len(k),
                mismatches=0,
                max_speed_error=np.max(abs(live["speed"] - ref["speed"])),
            )
        )
    return out


def compare(split, cfg):
    b, a = read(split)
    p = paths(split, a)
    k = a["row"]
    o = ceiling(a, p["geometry"][0], cfg)
    groups = {"static": [reference.read(split)], "late": [late.read(split)]}
    rows = []
    for arm in ("geometry", "cf", "ppo", "sense", "motion"):
        out = [apply(b, a, z)[0] for z in p[arm]]
        groups[arm] = out
        for seed, v in enumerate(out):
            ok = v["status"][k] == 1
            rows.append(
                dict(
                    split=split,
                    arm=arm,
                    seed=seed,
                    events=len(k),
                    reachable=o["all"].sum(),
                    joint_only=o["requires_both"].sum(),
                    caught=(o["requires_both"] & ok).sum(),
                    rescued=(~o["geometry"] & ok).sum(),
                    lost=(o["geometry"] & ~ok).sum(),
                    missed=(o["all"] & ~ok).sum(),
                    missed_by_all=(~o["all"]).sum(),
                    parent_lost=((b["status"][k] == 1) & ~o["all"]).sum(),
                )
            )
    d, _ = aggregate(groups)
    pairs = [
        dict(split=split, arm=arm, ref="static", **interval(d[arm] - d["static"]))
        for arm in ("late", "geometry", "cf", "ppo")
    ]
    write(
        split + "_legacy.csv",
        [dict(arm=k, **dict(zip(NAMES, v[0], strict=True))) for k, v in d.items()],
        ROOT,
    )
    return rows, pairs


def main(workers):
    cfg = freeze()
    jobs = []
    for split in ("test", "six"):
        _, a = read(split)
        p = paths(split, a)
        s = design(split)
        o = ceiling(a, p["geometry"][0], cfg)
        ids = np.unique(
            np.r_[np.arange(160), a["row"][o["requires_both"]][:48], a["row"][-48:]]
        )
        if ids.max() >= len(s["keys"]):
            raise ValueError("invalid trajectory")
        for z in range(0, len(CHECKS), 4):
            jobs.append((split, ids, cfg, CHECKS[z : z + 4]))
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for block in pool.map(replay, jobs) for r in block]
    write("replay.csv", rows, ROOT)
    print("direct flights matched", sum(r["n"] for r in rows), flush=True)
    cases = []
    contrasts = []
    for split in ("test", "six"):
        rows, pairs = compare(split, cfg)
        cases.extend(rows)
        contrasts.extend(pairs)
    write("capture.csv", cases, ROOT)
    write("legacy_pairs.csv", contrasts, ROOT)
    print("audit ok")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=3)
    main(p.parse_args().workers)
