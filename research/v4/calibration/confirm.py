"""Independent CPU flights for five locked arms and all nine potential first actions."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from ..approach.spec import save
from ..braking.safety import terminal
from ..conditional.spec import store
from ..lookback.branches import prefix, follow
from ..lookback.confirm import RESULT, pack
from ..lookback.policy import Selector, HistoryNavigator
from ..timing.experiment import METRICS
from ..twostep.live import Navigator
from ..twostep.physics import A
from ..twostep.policy import rule, Agent
from ..twostep.world import BLOCK, SERVICE, PANELS, environment, part, sha
from ..window.score import write
from .crossfit import LOCAL, ROOT
from .freeze import verify, read
from .policy import models, probabilities, propose, Controller
from .report import report, ARMS

FIRST = 57000001
N = 38400


def design():
    rng = np.random.default_rng([49601, FIRST])
    z = np.concatenate([rng.permutation(BLOCK) for _ in range(N // BLOCK)])
    draws = rng.integers(3, size=(N, 8))
    last = np.maximum.accumulate(
        (rng.random(draws.shape) >= 0.8) * np.arange(8), axis=1
    )
    return dict(
        keys=FIRST + np.arange(N),
        panels=np.array(PANELS)[z // 4 % len(PANELS)],
        codes=z % 4,
        budget=np.full(N, 8),
        plan=SERVICE[np.take_along_axis(draws, last, axis=1)],
    )


def limit(arm, lock):
    return lock["selection"]["threshold"] if arm == "joint" else 0.0


def pilot(n, arm, lock, nets, fitted):
    cfg = lock["cfg"]
    if arm == "geometry":
        return Navigator(n, Agent(arm, 0, cfg))
    if arm in ("summary", "history"):
        policy = Selector(nets[arm], arm, cfg, 0.0)
        if arm == "summary":
            return Navigator(n, policy)
    elif arm in ("cal_history", "joint"):
        policy = Controller(cfg, nets, fitted, arm, limit(arm, lock))
    else:
        raise ValueError("unregistered direct arm")
    return HistoryNavigator(n, policy)


def direct(env, arm, lock, nets, fitted):
    who = pilot(env.n, arm, lock, nets, fitted)
    while (env.status == 0).any():
        env.step(*who.step(env.observe()))
    final = terminal(env)
    return dict(**{k: final[k] for k in METRICS}, choice=who.choice, times=who.times)


def audit(base, roots, groups, lock, fitted):
    idx = roots["row"]
    n = len(base["status"])
    if (
        not len(idx)
        or idx[0] < 0
        or idx[-1] >= n
        or (np.diff(idx) <= 0).any()
        or roots["status"].shape != (len(idx), A)
        or not np.isin(roots["status"], (1, 2, 3, 4)).all()
    ):
        raise ValueError("invalid trigger records")
    np.testing.assert_array_equal(
        roots["choice"][:, :, 0], np.broadcast_to(np.arange(A), (len(idx), A))
    )
    np.testing.assert_array_equal(
        roots["times"][:, :, 0], np.broadcast_to(roots["t1"][:, None], (len(idx), A))
    )
    x, h = roots["x1"], roots["history"]
    g = rule(x, 0, lock["cfg"])
    decisions = propose(fitted, roots["p"], g, x, h)
    error = 0.0
    for arm in ARMS:
        policy = groups[arm]
        selected = (
            g if arm == "geometry" else decisions[arm].choose(g, limit(arm, lock))
        )
        np.testing.assert_array_equal(np.flatnonzero(policy["choice"][:, 0] >= 0), idx)
        for k in RESULT:
            expected = base[k].copy() if k in METRICS else np.full((n, 3), -1, int)
            expected[idx] = roots[k][np.arange(len(idx)), selected]
            if k == "speed":
                error = max(error, abs(policy[k] - expected).max().item())
                np.testing.assert_allclose(policy[k], expected, atol=1e-9, rtol=0)
            else:
                np.testing.assert_array_equal(policy[k], expected, err_msg=f"{arm}/{k}")
    return error, decisions


def simulate(block, lock, nets, fitted):
    base, roots, snapshot = prefix(block)
    initial = environment(block)
    groups = {
        arm: direct(initial.take(np.arange(initial.n)), arm, lock, nets, fitted)
        for arm in ARMS
    }
    roots["p"] = probabilities(nets, roots["x1"], roots["history"])
    roots.update(follow(snapshot, lock["cfg"]))
    audit(base, roots, groups, lock, fitted)
    return base, roots, groups


def unpack(path, tag, block):
    with np.load(path, allow_pickle=False) as d:
        if d["tag"].item() != tag:
            raise ValueError("other confirmation lock")
        for k, v in block.items():
            np.testing.assert_array_equal(d[k], v)
        base = {k: d["base_" + k] for k in METRICS}
        roots = {k[5:]: d[k] for k in d.files if k.startswith("root_")}
        groups = {a: {k: d[a + "_" + k] for k in RESULT} for a in ARMS}
    return base, roots, groups


def init():
    torch.set_num_threads(1)
    global networks
    networks = models()


def acquire(job):
    path, tag, block, lock, fitted = job
    result = simulate(block, lock, networks, fitted)
    save(path, tag=tag, **block, **pack(*result))


def assemble(output, s, lock, fitted, tag, workers):
    folder = LOCAL / "confirm" / tag
    jobs = [
        (folder / f"{i}.npz", tag, part(s, slice(i, i + BLOCK)), lock, fitted)
        for i in range(0, N, BLOCK)
    ]
    missing = [job for job in jobs if not job[0].exists()]
    if missing:
        with ProcessPoolExecutor(workers, initializer=init) as pool:
            for count, _ in enumerate(
                pool.map(acquire, missing), len(jobs) - len(missing) + 1
            ):
                if count % 10 == 0:
                    print("audited blocks", count, "/", len(jobs), flush=True)
    pieces = []
    for j, (path, _, block, _, _) in enumerate(jobs):
        base, roots, groups = unpack(path, tag, block)
        roots["row"] += j * BLOCK
        pieces.append(pack(base, roots, groups))
    joined = {k: np.concatenate([r[k] for r in pieces]) for k in pieces[0]}
    if verify(output) != lock:
        raise ValueError("lock changed during simulation")
    save(output / "confirm_raw.npz", tag=tag, **s, **joined)


def main(output, workers, check):
    torch.set_num_threads(1)
    lock = verify(output)
    fitted = read(output / "models.json")
    tag = sha(output / "lock.json")
    marker = output / "confirm_audit.json"
    check = check or marker.exists()
    raw = output / "confirm_raw.npz"
    s = design()
    if check:
        expected = read(marker)
        if expected["tag"] != tag or any(
            sha(output / k) != v for k, v in expected["artifacts"].items()
        ):
            raise ValueError("changed 4.9L evidence")
    elif not raw.exists():
        assemble(output, s, lock, fitted, tag, workers)
    base, roots, groups = unpack(raw, tag, s)
    p = probabilities(models(), roots["x1"], roots["history"])
    np.testing.assert_array_equal(roots["p"], p)
    error, decisions = audit(base, roots, groups, lock, fitted)
    print("verified direct flights", len(ARMS) * N, "triggers", len(p), flush=True)
    tables, outcome = report(groups, roots, decisions, lock)
    files = [raw.name]
    for key, records in tables.items():
        name = "confirm_" + key + ".csv"
        files.append(name)
        if check:
            with (output / name).open(encoding="utf8", newline="") as f:
                if list(csv.DictReader(f)) != [
                    {k: str(v) for k, v in row.items()} for row in records
                ]:
                    raise ValueError("failed to reproduce " + name)
        else:
            write(name, records, output)
    summary = dict(
        tag=tag,
        first=FIRST,
        last=FIRST + N - 1,
        layouts=N,
        triggers=len(p),
        direct_flights=N * len(ARMS),
        root_outcomes=A * len(p),
        max_speed_error=error,
        mismatches=0,
        artifacts={name: sha(output / name) for name in files},
        **outcome,
    )
    if verify(output) != lock:
        raise ValueError("lock changed during reporting")
    if check:
        if summary != expected:
            raise ValueError("inconsistent confirmation audit")
    else:
        store(marker, summary)
    print("4.9L", outcome, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    main(args.output, args.workers, args.check)
