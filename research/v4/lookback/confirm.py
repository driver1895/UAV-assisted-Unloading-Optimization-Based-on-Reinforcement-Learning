"""Locked fresh confirmation with full online flights and separate nine-action evidence."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from ..approach.spec import save
from ..braking.safety import terminal
from ..conditional.spec import store
from ..timing.experiment import METRICS
from ..twostep.live import Navigator
from ..twostep.physics import A
from ..twostep.policy import Agent, rule
from ..twostep.world import BLOCK, SERVICE, PANELS, environment, part, sha
from ..uplift.policy import GeometryFallback, load_models
from ..window.score import write
from .branches import prefix, follow
from .collect import ROOT, LOCAL, J
from .diagnose import prior_probs, cost_score
from .freeze import verify_lock
from .policy import Selector, HistoryNavigator, load, predict, VIEWS
from .report import report, ARMS

FIRST = 56000001
N = 19200
RESULT = (*METRICS, "choice", "times")


def design():
    rng = np.random.default_rng([49601, FIRST])
    order = np.concatenate([rng.permutation(BLOCK) for _ in range(N // BLOCK)])
    draws = rng.integers(3, size=(N, 8))
    last = np.maximum.accumulate(
        (rng.random(draws.shape) >= 0.8) * np.arange(8), axis=1
    )
    return dict(
        keys=FIRST + np.arange(N),
        panels=np.array(PANELS)[order // 4 % len(PANELS)],
        codes=order % 4,
        budget=np.full(N, 8),
        plan=SERVICE[np.take_along_axis(draws, last, axis=1)],
    )


def controllers(output, lock):
    head = lock["selection"]["head"]
    return {"j": load_models(J), **{v: load(output, head, v) for v in VIEWS}}


def direct(env, arm, lock, models):
    cfg = lock["cfg"]
    threshold = lock["selection"]["threshold"]
    if arm == "geometry":
        who = Navigator(env.n, Agent(arm, 0, cfg))
    elif arm == "j":
        who = Navigator(env.n, GeometryFallback(cfg, models[arm], lock["j_threshold"]))
    else:
        agent = Selector(models[arm], arm, cfg, threshold)
        who = (
            HistoryNavigator(env.n, agent)
            if arm == "history"
            else Navigator(env.n, agent)
        )
    while (env.status == 0).any():
        env.step(*who.step(env.observe()))
    result = terminal(env)
    return dict(
        **{k: result[k] for k in METRICS},
        choice=who.choice,
        times=who.times,
    )


def audit(base, roots, groups, lock):
    n = len(base["status"])
    rows = roots["row"]
    if rows[0] < 0 or rows[-1] >= n or (np.diff(rows) <= 0).any():
        raise ValueError("invalid trigger rows")
    if (
        roots["status"].shape != (len(rows), A)
        or not np.isin(roots["status"], (1, 2, 3, 4)).all()
    ):
        raise ValueError("unresolved root counterfactual")
    np.testing.assert_array_equal(
        roots["choice"][:, :, 0], np.broadcast_to(np.arange(A), (len(rows), A))
    )
    np.testing.assert_array_equal(
        roots["times"][:, :, 0], np.broadcast_to(roots["t1"][:, None], (len(rows), A))
    )
    geometry = rule(roots["x1"], 0, lock["cfg"])
    r = np.arange(len(rows))
    largest_error = 0.0
    for arm in ARMS:
        record = groups[arm]
        choice = geometry
        if arm != "geometry":
            p = roots[arm + "_p"]
            if (
                p.shape != (len(rows), A, 2)
                or not np.isfinite(p).all()
                or (p < 0).any()
                or (p.sum(2) > 1.000001).any()
            ):
                raise ValueError("invalid action probability")
            score = cost_score(p, geometry, 2 if arm == "j" else 1)
            limit = (
                lock["j_threshold"] if arm == "j" else lock["selection"]["threshold"]
            )
            choice = np.where(score.max(1) > limit, score.argmax(1), geometry)
        np.testing.assert_array_equal(np.flatnonzero(record["choice"][:, 0] >= 0), rows)
        for key in RESULT:
            if key in METRICS:
                expected = base[key].copy()
            else:
                expected = np.full((n, 3), -1, int)
            expected[rows] = roots[key][r, choice]
            if key == "speed":
                largest_error = max(
                    largest_error, float(abs(record[key] - expected).max())
                )
                np.testing.assert_allclose(record[key], expected, atol=1e-9, rtol=0)
            else:
                np.testing.assert_array_equal(
                    record[key], expected, err_msg=f"{arm}/{key}"
                )
    return largest_error


def acquire(job):
    path, tag, block, lock = job
    base, roots, snap = prefix(block)
    pristine = environment(block)
    # Each live controller only receives public observations. Enumerate
    # alternative outcomes after these online decisions have been taken.
    groups = {
        arm: direct(pristine.take(np.arange(pristine.n)), arm, lock, worker_models)
        for arm in ARMS
    }
    x, h = roots["x1"], roots["history"]
    roots["j_p"] = prior_probs(x)
    for view in VIEWS:
        roots[view + "_p"] = predict(worker_models[view], x, h, view)
    roots.update(follow(snap, lock["cfg"]))
    audit(base, roots, groups, lock)
    save(path, tag=tag, **block, **pack(base, roots, groups))


def pack(base, roots, groups):
    return {
        **{"base_" + k: v for k, v in base.items()},
        **{"root_" + k: v for k, v in roots.items()},
        **{
            arm + "_" + k: v
            for arm, record in groups.items()
            for k, v in record.items()
        },
    }


def unpack(path, tag, s):
    with np.load(path, allow_pickle=False) as data:
        if data["tag"].item() != tag:
            raise ValueError("mismatched confirmation lock")
        for k, v in s.items():
            np.testing.assert_array_equal(data[k], v)
        base = {k: data["base_" + k] for k in METRICS}
        roots = {k[5:]: data[k] for k in data.files if k.startswith("root_")}
        groups = {a: {k: data[a + "_" + k] for k in RESULT} for a in ARMS}
    return base, roots, groups


def worker_init(output, lock):
    torch.set_num_threads(1)
    global worker_models
    worker_models = controllers(output, lock)


def assemble(output, lock, tag, s, workers):
    folder = LOCAL / "confirm" / tag
    jobs = [
        (folder / f"{i}.npz", tag, part(s, slice(i, i + BLOCK)), lock)
        for i in range(0, N, BLOCK)
    ]
    missing = [job for job in jobs if not job[0].exists()]
    if missing:
        with ProcessPoolExecutor(
            workers, initializer=worker_init, initargs=(output, lock)
        ) as pool:
            for count, _ in enumerate(
                pool.map(acquire, missing), len(jobs) - len(missing) + 1
            ):
                if count % 5 == 0:
                    print("verified flight blocks", count, "/", len(jobs), flush=True)
    pieces = []
    for offset, (path, _, block, _) in enumerate(jobs):
        base, roots, groups = unpack(path, tag, block)
        roots["row"] += offset * BLOCK
        pieces.append(pack(base, roots, groups))
    combined = {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    if verify_lock(output) != lock:
        raise ValueError("lock changed during confirmation")
    save(output / "confirm_raw.npz", tag=tag, **s, **combined)


def main(output, workers, check):
    torch.set_num_threads(1)
    lock = verify_lock(output)
    tag = sha(output / "lock.json")
    s = design()
    marker = output / "confirm_audit.json"
    if marker.exists():
        check = True
    if check:
        expected = json.loads(marker.read_text(encoding="utf8"))
        if expected["tag"] != tag or any(
            sha(output / k) != v for k, v in expected["artifacts"].items()
        ):
            raise ValueError("modified confirmation evidence")
    elif not (output / "confirm_raw.npz").exists():
        assemble(output, lock, tag, s, workers)
    base, roots, groups = unpack(output / "confirm_raw.npz", tag, s)
    error = audit(base, roots, groups, lock)
    # Re-score the stored public records, without reading other branches.
    models = controllers(output, lock)
    for view in VIEWS:
        p = predict(models[view], roots["x1"], roots["history"], view)
        np.testing.assert_array_equal(p, roots[view + "_p"])
    np.testing.assert_allclose(
        prior_probs(roots["x1"]), roots["j_p"], rtol=0, atol=1e-6
    )
    tables, decision = report(groups, roots, lock)
    names = ["confirm_raw.npz"]
    for key, rows in tables.items():
        name = "confirm_" + key + ".csv"
        names.append(name)
        if check:
            with (output / name).open(encoding="utf8", newline="") as f:
                records = list(csv.DictReader(f))
            if records != [{k: str(v) for k, v in r.items()} for r in rows]:
                raise ValueError(f"cannot reproduce {name}")
        else:
            write(name, rows, output)
    result = dict(
        tag=tag,
        layouts=N,
        first=FIRST,
        last=FIRST + N - 1,
        direct_flights=N * len(ARMS),
        triggers=len(roots["row"]),
        root_outcomes=len(roots["row"]) * A,
        max_speed_error=error,
        mismatches=0,
        artifacts={k: sha(output / k) for k in names},
        **decision,
    )
    if check:
        if expected != result:
            raise ValueError("audit summary disagrees")
    else:
        store(marker, result)
    print("4.9K", decision, "triggers", result["triggers"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    main(options.output, options.workers, options.check)
