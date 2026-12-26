"""B0 visibility study. Full random-phase flights and separate event-aligned forks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import gzip
import json
from pathlib import Path
import time

import numpy as np
from .config import Config
from .env.corners import CORNERS, corner
from .env.sim import Sim
from .evaluate import digest, provenance, schedule
from .policies.geometric import Geometric

# Each trace row is a decision before application of its action. Final pose is separate.
COLUMNS = "tick x y vx vy frame age_ms cmd_x cmd_y".split()


def target_pixels(sim, ignore_screen=False, unlimited=False):
    """Count mid-row primary rays hitting box 1. Offline, yaw zero, level B0 only."""
    if sim.yaw != 0 or sim.pos[2] != 2.0:
        raise ValueError("Expected yaw zero and altitude 2 m")
    cam = sim.camera
    directions = np.column_stack(
        (
            np.ones_like(cam.left),
            cam.left,
            np.full_like(cam.left, cam.up[sim.cfg.height // 2]),
        )
    )
    if (directions == 0).any():
        raise ValueError("Study expects even resolution")
    slabs = (sim.world.boxes[:, :, None, :] - sim.pos) / directions
    near = slabs.min(axis=1).max(axis=2)
    far = slabs.max(axis=1).min(axis=2)
    dist = np.where((near > 0) & (near <= far), near, np.inf)
    if ignore_screen:
        dist[0] = np.inf
    z = dist[1]
    return int(
        np.count_nonzero(
            np.isfinite(z)
            & (z >= sim.cfg.near)
            & (z <= (np.inf if unlimited else sim.cfg.far))
            & (dist.argmin(axis=0) == 1)
        )
    )


def step(s, p, trace, scale=1.0):
    a = p.act(s.obs).copy()
    a[:3] *= scale
    f = s.queue.latest
    trace.append(
        [
            s.tick,
            *s.pos[:2],
            *s.vel[:2],
            f.number if f else -1,
            round(s.obs.age * 1000),
            *a[:2],
        ]
    )
    s.step(a)


def flight(s, p, trace, slow=False):
    start = s.decisions
    while not s.outcome:
        step(s, p, trace, 0.5 if slow and s.decisions - start < 5 else 1.0)
    end = [s.tick, *s.pos[:2], *s.vel[:2]]
    return dict(
        trace=trace,
        end=end,
        outcome=s.outcome,
        drops=sorted(s.drops),
        exposed=sum(d < s.decisions for d in s.drops),
    )


def run_case(job):
    folder, scene, v, r, seed = job
    cfg = Config(max_speed=v, far=r)
    w = corner(scene, seed, cfg.radius)
    layout = dict(
        size=w.size.tolist(),
        boxes=w.boxes.tolist(),
        start=w.start.tolist(),
        goal=w.goal.tolist(),
        witness=w.witness.tolist(),
    )
    key = f"{scene}-v{v}-r{r}-{seed}"
    s = Sim(cfg)
    s.reset(scene, seed, world=w)
    p = Geometric(cfg)
    trace = []
    screen_blocked = False
    range_blocked = False
    # This trigger is computed offline. The capture is pending until the next decision.
    while not s.outcome:
        pixels = target_pixels(s)
        if pixels:
            break
        if target_pixels(s, unlimited=True):
            range_blocked = True
        if target_pixels(s, ignore_screen=True, unlimited=True) and not target_pixels(
            s, unlimited=True
        ):
            screen_blocked = True
        step(s, p, trace)
    visible = None if s.outcome else s.decisions
    event = None
    runs = {}
    if visible is not None:
        event = dict(
            decision=visible,
            pixels=pixels,
            axial_m=float(w.boxes[1, 0, 0] - s.pos[0]),
            speed=float(np.linalg.norm(s.vel)),
            screen_blocked=screen_blocked,
            range_blocked=range_blocked,
        )
    # Do not fabricate a pre-event image at reset. All tasks enter the random-phase analysis.
    if visible and s.tick + 2 * cfg.physics_hz <= s.deadline:
        for name, missed, slow in [
            ("N2", 0, True),
            ("B1", 8, False),
            ("B2", 8, True),
            ("H4", 4, False),
        ]:
            runs[name] = flight(s.fork(missed), deepcopy(p), trace.copy(), slow)
    runs["N1"] = flight(s, p, trace)
    for name, mode in [("R", "burst"), ("S", "shuffle")]:
        sim = Sim(cfg)
        # Independent of the map generator. Use shared fault positions within a seed.
        slots = schedule(mode, seed, 100)
        sim.reset(scene, seed, world=w, drops=slots)
        runs[name] = flight(sim, Geometric(cfg), [])
    record = dict(
        key=key,
        scene=scene,
        v=v,
        far=r,
        seed=seed,
        layout=layout,
        layout_hash=digest(layout),
        deadline=s.deadline,
        event=event,
        runs=runs,
    )
    with gzip.open(
        Path(folder) / (key + ".json.gz"), "xt", encoding="utf8", compresslevel=2
    ) as stream:
        json.dump(record, stream, allow_nan=False, separators=(",", ":"))
    return key


def jobs(plan, folder):
    if plan["protocol"] != "b0-visibility-v1" or plan["seed_start"] < 0:
        raise ValueError("Invalid protocol or seed")
    seen = set()
    for scene, v, r, count in plan["groups"]:
        if scene not in CORNERS or (scene, v, r) in seen or count < 1:
            raise ValueError("Invalid or duplicate group")
        seen.add((scene, v, r))
        Config(max_speed=v, far=r)
        for i in range(count):
            yield (str(folder), scene, v, r, plan["seed_start"] + i)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", default="configs/study2.json")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text(encoding="utf8"))
    todo = list(jobs(plan, args.output))
    args.output.mkdir(parents=True, exist_ok=False)
    meta = dict(
        **provenance(Config()),
        plan=plan,
        columns=COLUMNS,
        workers=args.workers,
        policy="B0",
        overrides=["max_speed", "far"],
        n=len(todo),
    )
    (args.output / "manifest.json").write_text(
        json.dumps(meta, indent=2), encoding="utf8"
    )
    start = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        for i, key in enumerate(pool.map(run_case, todo), 1):
            if i % 10 == 0 or i == len(todo):
                print(
                    i, len(todo), key, round(time.perf_counter() - start, 1), flush=True
                )


if __name__ == "__main__":
    main()
