"""Run paired development scenarios, preserving raw timings and outcome counts."""

import csv
import hashlib
import json
import platform
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import numpy as np

from .env.sim import Sim
from .policies.geometric import Geometric


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def provenance(cfg):
    root = Path(__file__).parent
    return dict(
        config=asdict(cfg),
        config_sha256=digest(asdict(cfg)),
        sources_sha256=digest(
            {
                p.relative_to(root).as_posix(): p.read_text(encoding="utf8")
                for p in sorted(root.rglob("*.py"))
            }
        ),
        numpy=np.__version__,
        python=platform.python_version(),
        backend="cpu-point-mass-v1",
    )


def schedule(mode, seed, length):
    """Discard 8 delivery slots per full 100-slot block, excluding reset."""
    rng = np.random.default_rng([seed, 537])
    slots = []
    for i in range(1, length - 98, 100):
        if mode == "burst":
            start = int(rng.integers(0, 93))
            slots.extend(range(i + start, i + start + 8))
        elif mode == "shuffle":
            slots.extend((i + rng.choice(100, size=8, replace=False)).tolist())
        elif mode != "normal":
            raise ValueError(mode)
    return sorted(s for s in slots if s <= length)


def episode(cfg, scene, seed, mode, folder):
    sim = Sim(cfg)
    sim.reset(scene, seed)
    # Stop scheduling before the earliest possible arrival for either policy.
    minimum_s = (
        max(0, np.linalg.norm(sim.world.goal - sim.pos) - cfg.goal_radius)
        / cfg.max_speed
    )
    drops = schedule(mode, seed, int(minimum_s * cfg.policy_hz))
    sim.drops = frozenset(drops)
    policy = Geometric(cfg)
    w = sim.world
    layout = dict(
        size=w.size.tolist(),
        boxes=w.boxes.tolist(),
        start=w.start.tolist(),
        goal=w.goal.tolist(),
        witness=w.witness.tolist(),
    )
    trace = []
    distance = total = 0.0
    key = f"{scene}-{seed}-{mode}"
    with (folder / (key + ".csv")).open("x", newline="", encoding="utf8") as stream:
        log = csv.writer(stream)
        log.writerow(
            "tick x y z vx vy vz yaw cmd_x cmd_y cmd_z yaw_rate outcome".split()
        )
        while sim.outcome is None:
            f, o = sim.queue.latest, sim.obs
            action = policy.act(o)
            trace.append(
                dict(
                    tick=sim.tick,
                    pos=sim.pos.tolist(),
                    vel=sim.vel.tolist(),
                    yaw=sim.yaw,
                    frame=f.number if f else None,
                    capture=f.capture if f else None,
                    delivery=f.delivery if f else None,
                    fresh=o.fresh,
                    age=o.age,
                    suppressed=sim.decisions in sim.drops,
                    action=action.tolist(),
                )
            )
            before = sim.pos.copy()
            _, reward, _, _ = sim.step(action)
            total += reward
            for row in sim.physics_log:
                pos = np.asarray(row[1:4])
                distance += np.linalg.norm(pos - before)
                before = pos
            log.writerows(sim.physics_log)
    result = dict(
        name=key,
        seed=seed,
        scene=scene,
        mode=mode,
        policy="B0",
        outcome=sim.outcome,
        seconds=sim.tick / cfg.physics_hz,
        deadline=sim.deadline / cfg.physics_hz,
        distance_m=float(distance),
        reward=total,
        map_sha256=digest(layout),
        suppressed=sum(t["suppressed"] for t in trace),
        max_age_ms=max(0, max(t["age"] for t in trace)) * 1000,
    )
    record = dict(
        result=result,
        layout=layout,
        drops=drops,
        trace=trace,
        end=dict(tick=sim.tick, pos=sim.pos.tolist(), vel=sim.vel.tolist()),
    )
    (folder / (key + ".json")).write_text(
        json.dumps(record, allow_nan=False), encoding="utf8"
    )
    return result


def evaluate(cfg, scenes, modes, seeds, output):
    folder = Path(output)
    folder.mkdir(exist_ok=False, parents=True)
    meta = dict(**provenance(cfg), scenes=scenes, modes=modes, seeds=seeds)
    (folder / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    results = []
    for scene in scenes:
        for seed in seeds:
            for mode in modes:
                row = episode(cfg, scene, seed, mode, folder)
                print(row["name"], row["outcome"], f"{row['seconds']:.3f}s", flush=True)
                results.append(row)
    counts = Counter(row["outcome"] for row in results)
    summary = dict(
        counts=counts,
        n=len(results),
        success_rate=counts["success"] / len(results),
        episodes=results,
    )
    (folder / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf8"
    )
    print(dict(counts), folder.resolve())
