"""Use identical source worlds for candidate aim points, with inherited motion or a servo."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from ..braking.safety import terminal
from ..conditional.cost import risk, severity
from ..conditional.pilot import Pilot
from ..conditional.world import episode
from ..dynamic.control import command, reference
from ..window.score import write
from .predict import Forecast
from .spec import old, SEEDS, TRAIN, ROOT, layouts, assign
from .world import fleet

MODES = ("prior", "center", "shrink", "mean", "window", "blend")


def guide(o):
    vx = np.full(len(o.active), 2.55)
    u = 3.4 * (o.target - o.xyz[:, 1:]) - 0.30 * o.vel[:, 1:]
    cmd = command(o, np.stack((vx, u[:, 1].clip(-1.7, 1.7)), axis=1))
    cmd[:, 1] = u[:, 0].clip(-1.45, 1.45)
    return cmd


def flight(keys, p, c, s, mode, arm):
    e = fleet(keys, p, c)
    ep = episode(e)
    pilot = Pilot(old(s))
    obs = Forecast(e.n)
    while (e.status == 0).any():
        o = ep.observe()
        slots = ep.slots(o)
        obs.update(o)
        v = obs.view(o, mode)[0]
        if arm == "motion":
            cmd = pilot.step(v, slots)[0]
        elif arm == "servo":
            cmd = guide(v)
        elif arm == "geometry":
            cmd = command(v, reference(v))
        else:
            raise ValueError(arm)
        e.step(cmd, slots)
    return terminal(e)


def summary(data):
    return dict(
        success=float(np.mean(data["status"] == 1)),
        risk=float(risk(severity(data["status"], data["speed"]))),
        timeout=float(np.mean(data["status"] == 4)),
        shots=float(data["shots"].mean()),
        n=len(data["status"]),
    )


def job(arm_mode):
    torch.set_num_threads(1)
    arm, mode = arm_mode
    keys, p, c = assign(layouts("dev"), 0, 495)
    parts = [flight(keys, p, c, s, mode, arm) for s in SEEDS]
    full = {k: np.concatenate([a[k] for a in parts]) for k in parts[0]}
    out = []
    for panel in ("all", *TRAIN):
        k = (
            np.tile(p == panel, len(SEEDS))
            if panel != "all"
            else np.ones(len(p) * len(SEEDS), bool)
        )
        out.append(
            dict(
                arm=arm,
                mode=mode,
                panel=panel,
                **summary({key: v[k] for key, v in full.items()}),
            )
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    items = [(a, m) for a in ("motion", "servo") for m in MODES] + [
        ("geometry", "prior")
    ]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for group in pool.map(job, items):
            print(group[0], flush=True)
            rows.extend(group)
    write("screen.csv", rows, ROOT)
