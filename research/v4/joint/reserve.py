"""Explicit schedule intervention for the second-gate monitoring failure. No PPO retraining."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import numpy as np
import torch
from ..approach.spec import save
from ..conditional.spec import store
from ..conditional.metrics import summary, Paired
from ..conditional.pilot import physical
from ..conditional.world import episode
from ..conditional.gates import event
from ..dynamic.inputs import WAIT_S, commitment
from ..braking.safety import terminal
from ..window.score import write
from .flight import load
from .policy import Actor
from .spec import SEEDS, ROOT, RUN, sha
from .cohort import join
from .freeze import check
from .world import fleet

METHODS = ("J", "R1", "R2", "R3", "Search", "Both")
PANELS = ("shift", "id", "accel", "spline")
LOCK = ROOT / "reserve_lock.json"


def project(o, slots, method):
    if method not in METHODS:
        raise ValueError(method)
    if not np.array_equal(slots >= 0, o.eligible):
        raise ValueError("invalid event mask")
    if method == "J":
        return slots
    minimum = np.zeros_like(o.time)
    if method in ("Search", "Both"):
        minimum[o.eligible & (o.gate == 0) & (o.budget - o.left >= 2)] = 0.9
    if method.startswith("R") or method == "Both":
        k = 2 if method == "Both" else int(method[-1])
        first = o.eligible & (o.gate == 1) & o.known
        # Use a 10 cm margin relative to the existing release condition.
        release = (o.dist - 0.35) / np.maximum(o.vel[:, 0], 1.2)
        opportunities = np.maximum(o.left - k, 0)
        needed = release - opportunities * (WAIT_S[-1] + o.delay)
        minimum[first] = needed[first].clip(0, WAIT_S[-1])
    lower = np.searchsorted(WAIT_S, minimum).clip(0, len(WAIT_S) - 1)
    return np.where(o.eligible, np.maximum(slots, lower), -1)


@torch.no_grad()
def replay(e, s, method):
    ep = episode(e)
    heads = load(s, "J")
    actor = Actor(s, heads, e.n)
    fired = np.full((e.n, 2), -1, int)
    changes = np.zeros(e.n, int)
    plane = np.zeros((e.n, 2))
    position = plane.copy()
    while (e.status == 0).any():
        o = ep.observe()
        cmd, slots, info = actor.step(o)
        new = project(o, slots, method)
        diff = new != slots
        if diff.any():
            rem = torch.from_numpy(commitment(o, new))
            adjusted = physical(
                actor.forecast.view(o, "window")[0], heads.mean(info[0], rem).numpy()
            )
            cmd[diff] = adjusted[diff]
            changes += diff
        k, g = np.nonzero(event(o, fired))
        fired[k, g] = e.ticks[k]
        plane[k, g] = o.xyz[k, 0] + o.dist[k]
        position[k, g] = o.xyz[k, 0]
        e.step(cmd, new)
    from ..window.collect import labels

    matched = labels(e, plane, position, fired)["match"][:, 1]
    reached = e.passed >= 1
    miss = (e.status == 2) & (e.passed == 1) & ~matched
    return dict(
        **terminal(e),
        miss=miss,
        blank=reached & ~matched,
        changes=changes,
        events=e.decisions,
        expired=e.expired,
    )


@dataclass(frozen=True)
class Block:
    split: str
    seed: int
    i: int
    panel: str
    keys: np.ndarray
    codes: np.ndarray

    def path(self, method):
        return (
            RUN
            / "reserve"
            / self.split
            / self.panel
            / f"s{self.seed}_{self.i}_{method}.npz"
        )


def groups(split):
    if split == "dev":
        for s, k in enumerate(np.split(np.arange(521001, 522281), 5)):
            yield Block(
                split,
                s,
                0,
                "shift",
                k,
                np.random.default_rng([49050, s]).permutation(len(k)) % 4,
            )
    elif split == "check":
        ids = np.arange(522501, 524549)
        c = np.random.default_rng(49051).permutation(len(ids)) % 4
        for p in PANELS:
            for s in SEEDS:
                for i, (k, x) in enumerate(zip(np.split(ids, 4), np.split(c, 4))):
                    yield Block(split, s, i, p, k, x)
    else:
        raise ValueError(split)


def worker(data):
    g, methods = data
    torch.set_num_threads(1)
    base = fleet(g.keys, g.panel, g.codes)
    for method in methods:
        result = replay(base.take(np.arange(base.n)), g.seed, method)
        save(
            g.path(method),
            **result,
            keys=g.keys,
            codes=g.codes,
            seed=np.full(len(g.keys), g.seed),
            implementation=sha(__file__),
            method=method,
            panel=g.panel,
        )
    return len(g.keys) * len(methods)


def read(g, m):
    with np.load(g.path(m), allow_pickle=False) as x:
        if (
            str(x["method"]) != m
            or str(x["panel"]) != g.panel
            or str(x["implementation"]) != sha(__file__)
        ):
            raise ValueError("wrong method or signature")
        for key, v in (
            ("keys", g.keys),
            ("codes", g.codes),
            ("seed", np.full(len(g.keys), g.seed)),
        ):
            np.testing.assert_array_equal(x[key], v)
        return {
            k: x[k] for k in x.files if k not in ("method", "implementation", "panel")
        }


def row(a):
    v = summary(a)
    return dict(
        n=v["n"],
        success=v["success"],
        collision=v["collision"],
        hits=v["collisions"],
        g1=v["g1"],
        g2=v["g2"],
        timeout=v["timeout"],
        boundary=v["boundary"],
        risk=v["risk"],
        miss=a["miss"].mean(),
        misses=a["miss"].sum(),
        blank=a["blank"].sum(),
        shots=v["shots"],
        busy_s=v["busy_s"],
        events=a["events"].sum(),
        changed=a["changes"].sum(),
        expired=a["expired"].sum(),
    )


def lock_data():
    return dict(
        implementation=sha(__file__),
        study=sha(ROOT / "lock.json"),
        protocol=sha(ROOT / "reserve.md"),
        dev=sha(ROOT / "reserve_dev.csv"),
    )


def select():
    rows = [
        dict(method=m, **row(join(read(g, m) for g in groups("dev")))) for m in METHODS
    ]
    ref = rows[0]
    for r in rows:
        r["feasible"] = bool(
            r["g1"] <= ref["g1"] + 0.01
            and r["success"] >= ref["success"] - 0.01
            and r["method"] != "J"
        )

    def ranking(v):
        return v["miss"], -v["success"], v["risk"], v["method"]

    candidates = [r for r in rows if r["feasible"]]
    chosen = min(candidates or rows[1:], key=ranking)
    write("reserve_dev.csv", rows, ROOT)
    store(
        LOCK,
        dict(**lock_data(), method=chosen["method"], exploratory=not bool(candidates)),
    )
    for r in rows:
        print(
            r["method"],
            r["misses"],
            round(r["g1"], 4),
            round(r["success"], 4),
            r["feasible"],
        )
    print("choice", chosen["method"])


def decision():
    cf = json.loads(LOCK.read_text(encoding="utf8"))
    if (
        any(cf[k] != v for k, v in lock_data().items())
        or cf["method"] not in METHODS[1:]
    ):
        raise RuntimeError("changed reserve lock")
    return cf


def score(method):
    summary_rows = []
    intervals = []
    b = Paired((5, 2048, 1))
    for panel in PANELS:
        result = {}
        for m in ("J", method):
            g = [x for x in groups("check") if x.panel == panel]
            v = join(read(x, m) for x in g)
            summary_rows.append(dict(panel=panel, method=m, **row(v)))
            result[m] = {k: x.reshape(5, 2048, 1) for k, x in v.items()}
            np.testing.assert_array_equal(
                result[m]["keys"],
                np.broadcast_to(np.arange(522501, 524549)[None, :, None], b.shape),
            )
            np.testing.assert_array_equal(
                result[m]["seed"], np.broadcast_to(np.arange(5)[:, None, None], b.shape)
            )
        save(
            ROOT / f"reserve_{panel}.npz",
            **{m + "_" + k: v for m, a in result.items() for k, v in a.items()},
        )
        for metric in ("miss", "blank", "g1", "g2", "success", "shots", "busy_s"):

            def values(a):
                if metric == "g1":
                    return (a["status"] == 2) & (a["passed"] == 0)
                if metric == "g2":
                    return (a["status"] == 2) & (a["passed"] == 1)
                if metric == "success":
                    return a["status"] == 1
                if metric == "busy_s":
                    return a["work"] / 200.0
                return a[metric]

            diff = values(result[method]).astype(float) - values(result["J"]).astype(
                float
            )
            low, high = np.quantile(b.mean(diff), [0.025, 0.975])
            intervals.append(
                dict(
                    panel=panel,
                    method=method,
                    metric=metric,
                    delta=diff.mean(),
                    low=low,
                    high=high,
                )
            )
    write("reserve_check.csv", summary_rows, ROOT)
    write("reserve_pairs.csv", intervals, ROOT)
    print(intervals[:7])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("dev", "check"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    check()
    if a.split == "dev" and LOCK.exists():
        raise FileExistsError("diagnostic already selected")
    methods = METHODS if a.split == "dev" else ("J", decision()["method"])
    todo = []
    for block in groups(a.split):
        needed = []
        for method in methods:
            if block.path(method).exists():
                if not a.resume:
                    raise FileExistsError(block.path(method))
                read(block, method)
            else:
                needed.append(method)
        if needed:
            todo.append((block, needed))
    with ProcessPoolExecutor(a.workers) as pool:
        for j, n in enumerate(pool.map(worker, todo), 1):
            if j % 5 == 0 or j in (1, len(todo)):
                print(j, len(todo), flush=True)
    if a.split == "dev":
        select()
    else:
        score(methods[-1])


if __name__ == "__main__":
    main()
