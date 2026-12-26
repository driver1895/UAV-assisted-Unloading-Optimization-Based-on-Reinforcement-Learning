"""Single-aircraft evaluation from ONNX files alone. Recheck held-out cases with no torch."""

import argparse
import csv
import gzip
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from .evaluation_world import REGIMES
from .perturb import CONDITIONS, environment
from .scene import Case
from .runtime import RuntimePilot, DEPLOY, SLOW, TARGETS
from .options import delivered
from .option_world import world, SHIFT_MODES, BASE_MODES

# Columns 3 and 4 are a deterministic alias in the archive and a dual detector.
REFERENCES = {0: "coverage", 1: "retuned", 2: "tuned", 5: "prior_best"}
BOOKINGS = (*REFERENCES.values(), "delayed", *SLOW)
MODES = ("noise", "combined", "heavy", "clean")
MODELS = ("tuned", "state", "joint", "distance", "motion")


def run(pilot, regime, seed, engine, mode="clean", frontend="legacy"):
    case = Case(seed, "sway", 200, 8)
    if mode in SHIFT_MODES:
        if frontend != "plane":
            raise ValueError("sensor shift diagnostics use the plane detector")
        fleet, meta = world([(regime, case)], mode, engine, return_info=True)
    else:
        fleet, meta = environment(
            [(regime, case)], mode, engine, True, frontend=frontend, return_info=True
        )
    pilot.reset()
    times = []
    while not fleet.status[0]:
        start = perf_counter_ns()
        action = pilot.decide(fleet.observe(), delivered(fleet))
        fleet.step(action.cmd, action.slots)
        times.append((perf_counter_ns() - start) * 1e-6)
    return dict(
        regime=regime,
        model=pilot.kind,
        booking=pilot.booking
        if pilot.options is not None
        else pilot.rule.name
        if pilot.kind in ("tuned", "height", "distance")
        else None,
        **(
            dict(
                a=int(pilot.options.action[0, 0]),
                b=int(pilot.options.action[0, 1]),
                t1=int(pilot.options.tick[0, 0]),
                t2=int(pilot.options.tick[0, 1]),
            )
            if pilot.options is not None
            else {}
        ),
        mode=mode,
        frontend=frontend,
        **meta[0],
        **fleet.metrics()[0],
        p95_ms=np.percentile(times, 95),
        max_ms=max(times),
        over50=int(np.sum(np.array(times) > 50)),
    )


# A worker reuses its sessions. run() always clears recurrent memory before takeoff.
@lru_cache(maxsize=len(MODELS) + 1 + len(BOOKINGS))
def get_pilot(root, model, booking=None):
    return RuntimePilot(root / "onnx", model, booking)


COMPARE = (
    "outcome",
    "shots",
    "passed",
    "delivered",
    "turn_index",
    "seconds",
    "busy",
    "expired",
    "steps",
    "useful",
    "exhausted",
    "x1",
    "x2",
    "wait_0",
    "wait_200",
    "wait_400",
    "wait_600",
    "wait_900",
    "wait_1200",
)


def compare(job):
    root, engine, model, regime, seed, ref, mode = job
    if model in TARGETS:
        r = run(get_pilot(root, model), regime, seed, engine, mode, "plane")
    elif mode:
        r = run(get_pilot(root, "height", model), regime, seed, engine, mode, "plane")
    else:
        r = run(get_pilot(root, model), regime, seed, engine)
    # Coverage stores identifiers and outcomes, not the generated scene geometry.
    keys = (
        tuple(k for k in COMPARE if k not in ("turn_index", "x1", "x2"))
        if mode
        else COMPARE
    )
    if model in SLOW:
        keys = (*keys, "a", "b", "t1", "t2")
    if (r["uid"], r["regime"]) != (ref["uid"], ref["regime"]):
        raise ValueError("wrong replay identity")
    mismatch = [k for k in keys if ("" if r[k] is None else str(r[k])) != ref[k]]
    return dict(
        regime=regime,
        model=model,
        mode=r["mode"],
        uid=r["uid"],
        status=r["outcome"],
        steps=r["steps"],
        mismatch=" ".join(mismatch),
        max_ms=r["max_ms"],
        p95_ms=r["p95_ms"],
        over50=r["over50"],
    )


def replay_jobs(root, engine, full, suite):
    if suite == "target":
        jobs = []
        with (root / "target_frozen.csv").open(encoding="utf8") as f:
            epochs = {r["model"]: int(r["epoch"]) for r in csv.DictReader(f)}
        for split, profiles, start, count in [
            ("test", BASE_MODES, 43001, 256),
            ("shift", SHIFT_MODES, 43401, 128),
        ]:
            for name in TARGETS:
                step = epochs["J" if name == "override" else name]
                for profile in profiles:
                    path = (
                        root
                        / "target_runs"
                        / f"{split}_{name}_{step}_{profile}_0.csv.gz"
                    )
                    with gzip.open(path, "rt", encoding="utf8") as f:
                        rows = list(csv.DictReader(f))
                    lookup = {(r["regime"], int(r["seed"])): r for r in rows}
                    if (
                        len(lookup) != count * 4
                        or len(rows) != len(lookup)
                        or any(
                            (
                                r["train"],
                                r["model"],
                                r["split"],
                                int(r["epoch"]),
                                r["mode"],
                            )
                            != ("0", name, split, step, profile)
                            for r in rows
                        )
                    ):
                        raise ValueError(f"wrong reference file {path}")
                    for g in REGIMES:
                        for seed in range(start, start + (count if full else 8)):
                            jobs.append(
                                (root, engine, name, g, seed, lookup[g, seed], profile)
                            )
        return jobs
    if suite == "options":
        tasks = []
        for split, modes, start, count in (
            ("test", BASE_MODES, 39001, 512),
            ("shift", SHIFT_MODES, 39601, 256),
        ):
            for mode in modes:
                for ri, regime in enumerate(REGIMES):
                    for block in range(count // 128 if full else 1):
                        index = ri * (count // 128) + block
                        path = (
                            root
                            / "option_online"
                            / f"{split}_{mode}_0_{index:02d}.csv.gz"
                        )
                        with gzip.open(path, "rt", encoding="utf8") as f:
                            rows = list(csv.DictReader(f))
                        by_key = {(t["model"], int(t["seed"])): t for t in rows}
                        if len(by_key) != 512 or any(
                            t["train"] != "0"
                            or t["mode"] != mode
                            or t["regime"] != regime
                            for t in rows
                        ):
                            raise ValueError(f"incomplete reference {path}")
                        for name in ("full", "partial", "quality"):
                            for seq in range(128 if full else 8):
                                seed = start + 128 * block + seq
                                tasks.append(
                                    (
                                        root,
                                        engine,
                                        name,
                                        regime,
                                        seed,
                                        by_key[name, seed],
                                        mode,
                                    )
                                )
        return tasks
    if suite == "coverage":
        jobs = []
        for i, name in REFERENCES.items():
            for mode in MODES:
                path = root / "coverage" / f"test_{mode}_0_{i:03d}.csv.gz"
                with gzip.open(path, "rt", encoding="utf8") as f:
                    rows = list(csv.DictReader(f))
                targets = {(r["regime"], int(r["seed"])): r for r in rows}
                if (
                    len(rows) != 1024
                    or len(targets) != len(rows)
                    or not all(
                        r["model"] == name
                        and r["mode"] == mode
                        and r["train"] == "0"
                        and r["stage"] == "test"
                        for r in rows
                    )
                ):
                    raise ValueError(f"incomplete or mislabeled reference {path}")
                for g in REGIMES:
                    for seed in range(37001, 37001 + (256 if full else 8)):
                        jobs.append(
                            (root, engine, name, g, seed, targets[g, seed], mode)
                        )
        return jobs
    if suite == "acceptance":
        archive = root / "acceptance" / "0.csv.gz"
        selected = MODELS
        start, count = 28001, 256
    elif suite == "forecast":
        archive = root / "forecast" / "test_tuned_0.csv.gz"
        selected = ("tuned", "height")
        start, count = 30001, 512
    else:
        raise ValueError(suite)
    with gzip.open(archive, "rt", encoding="utf8") as f:
        targets = {
            (
                "height" if r.get("variant") == "learned" else r["model"],
                r["regime"],
                int(r["seed"]),
            ): r
            for r in csv.DictReader(f)
        }
    jobs = [
        (root, engine, model, regime, seed, targets[model, regime, seed], None)
        for model in selected
        for regime in REGIMES
        for seed in range(start, start + (count if full else 8))
    ]
    return jobs


def verify(root, engine, full=False, workers=1, report=None, suite="acceptance"):
    jobs = replay_jobs(root, engine, full, suite)
    checks = []

    def collect(results):
        for r in results:
            checks.append(r)
            if len(checks) % (256 if full else 32) == 0:
                print(
                    r["model"],
                    len(checks),
                    "/",
                    len(jobs),
                    "mismatches",
                    sum(bool(c["mismatch"]) for c in checks),
                    flush=True,
                )

    if workers == 1:
        collect(map(compare, jobs))
    else:
        with ProcessPoolExecutor(workers) as pool:
            collect(pool.map(compare, jobs, chunksize=8))
    if report:
        with report.open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=checks[0].keys())
            writer.writeheader()
            writer.writerows(checks)
    print(len(checks), "flights", sum(c["steps"] for c in checks), "steps")
    mismatches = [r for r in checks if r["mismatch"]]
    if mismatches:
        raise RuntimeError(
            f"{len(mismatches)} closed-loop mismatches. First case {mismatches[0]}"
        )
    return checks


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=DEPLOY.parent)
    p.add_argument("--engine", choices=["auto", "native", "python"], default="auto")
    batch = p.add_mutually_exclusive_group()
    batch.add_argument(
        "--check", action="store_true", help="8 layouts per condition and model"
    )
    batch.add_argument(
        "--full", action="store_true", help="all conditions for this suite"
    )
    p.add_argument("--report", type=Path, help="optional comparison CSV")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--suite",
        choices=["acceptance", "forecast", "coverage", "options", "target"],
        default="acceptance",
        help="batch verification only",
    )
    p.add_argument("--regime", choices=REGIMES, default="mixed_blocks")
    p.add_argument("--seed", type=int, default=28001)
    p.add_argument(
        "--stress",
        choices=(*CONDITIONS, *SHIFT_MODES),
        default="clean",
        help="single flight perturbation",
    )
    p.add_argument(
        "--frontend",
        choices=["legacy", "gap", "plane"],
        default=None,
        help="depth detector. Target policies and shift diagnostics default to plane",
    )
    p.add_argument("--model", choices=(*MODELS, "height", *TARGETS), default="tuned")
    p.add_argument(
        "--booking", choices=BOOKINGS, help="eight-shot schedule for --model height"
    )
    a = p.parse_args()
    if a.booking and (a.model != "height" or a.check or a.full):
        p.error("--booking applies to a single flight with --model height")
    if a.check or a.full:
        if a.stress != "clean" or a.frontend is not None:
            p.error(
                "batch suites use their fixed profiles. For single flights omit --check and --full"
            )
        verify(a.out, a.engine, a.full, a.workers, a.report, a.suite)
    else:
        pilot = RuntimePilot(a.out / "onnx", a.model, a.booking)
        frontend = a.frontend or (
            "plane" if a.model in TARGETS or a.stress in SHIFT_MODES else "legacy"
        )
        result = run(pilot, a.regime, a.seed, a.engine, a.stress, frontend)
        for k, v in result.items():
            print(k, v)
