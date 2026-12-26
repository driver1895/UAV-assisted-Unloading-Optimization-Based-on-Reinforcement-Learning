"""Export actual trajectory samples for a standalone, offline experiment viewer."""

import csv
import json

import numpy as np
import torch

from ..braking.safety import terminal
from ..decision.options import fixed
from ..dynamic.scene import CFG, GOAL, HZ
from ..timing.control import PRE
from ..twostep.data import read
from ..twostep.live import Navigator
from ..twostep.physics import A
from ..twostep.policy import rule
from ..twostep.world import design as development_design, part, sha
from .branches import ForcedRoot, prefix
from .collect import ROOT, read_history
from .confirm import design, unpack
from .diagnose import cost_score
from .freeze import verify_lock
from .repeat import continuations


def read_csv(name):
    with (ROOT / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def record(s, cfg, motion=0):
    _, roots, snap = prefix(s)
    flight = snap.take(np.zeros(A, int), fixed())
    e = flight.e
    if motion:
        t = e.ticks[0]
        v = continuations(s["keys"][0], t)[motion]
        np.testing.assert_allclose(
            v[: t + 1], e.path[0, : t + 1, 1], rtol=0, atol=1e-12
        )
        e.path[:, t + 1 :, 1] = v[t + 1 :]
    pilot = Navigator(A, ForcedRoot(np.arange(A), cfg))
    pilot.ctrl = flight.ctrl
    logs = [[] for _ in range(A)]
    captures = [[] for _ in range(A)]
    frame = e.frame[0, 1]
    start = int(e.ticks[0])
    while True:
        for lane in range(A):
            tick = int(e.ticks[lane])
            if logs[lane] and logs[lane][-1][0] == tick - start:
                continue
            if logs[lane] and logs[lane][-1][1] > frame[1] + CFG.radius + 0.35:
                continue
            center = e.path[lane, tick, 1] - GOAL[1:]
            position = e.pose[lane, 1:3] - GOAL[1:]
            data = [
                e.pose[lane, 0] - frame[0],
                *position,
                *center,
                np.linalg.norm(e.pose[lane, 3:6]),
            ]
            logs[lane].append([tick - start, *np.round(data, 5).tolist()])
        if not (e.status == 0).any():
            break
        shot, _ = e.step(*pilot.step(e.observe()))
        for lane in np.flatnonzero(shot):
            captures[lane].append(int(e.capture[lane]) - start)
    final = terminal(e)
    trajectories = [
        dict(
            samples=logs[i],
            shots=captures[i],
            status=int(final["status"][i]),
            speed=round(float(final["speed"][i]), 5),
            late=int(pilot.choice[i, 1]),
            feedback=int(pilot.choice[i, 2]),
            duration=int(final["ticks"][i]) - start,
        )
        for i in range(A)
    ]
    details = dict(
        key=int(s["keys"][0]),
        family=str(s["panels"][0]),
        start=start,
        distance=round(float(roots["x1"][0, PRE.index("dist")]), 3),
        aperture=frame[1:].round(6).tolist(),
        receipts=roots["history"][0].astype(float).round(5).tolist(),
    )
    return details, trajectories, final, pilot


def paired_example(cfg):
    with np.load(ROOT / "repeated.npz", allow_pickle=False) as d:
        rows, motion = d["motion_row"], d["motion"]
    _, tree = read("valid")
    idx = np.searchsorted(tree["row"], rows)
    geometry = rule(tree["x1"][idx], 0, cfg)
    hist = read_history("valid")["history"][idx]
    # A real rescue against geometry in the original future, a loss in a
    # different future at the identical prefix. Prefer a second-gate receipt.
    win = motion == 1
    geo = win[np.arange(len(rows)), :, geometry]
    reverse = (
        (~geo[:, 0] & (hist[:, :, 7] == 2).any(1))[:, None, None]
        & win[:, 0, None, :]
        & geo[:, :, None]
        & ~win
    )
    i, future, action = np.argwhere(reverse)[0]
    s = part(development_design("valid"), [rows[i]])
    details, original, a, _ = record(s, cfg)
    other, variant, b, _ = record(s, cfg, int(future))
    if other != details:
        raise ValueError("replayed prefix changed")
    np.testing.assert_array_equal(a["status"], motion[i, 0])
    np.testing.assert_array_equal(b["status"], motion[i, future])
    return dict(
        **details,
        kind="motion",
        geometry=int(geometry[i]),
        initial=int(action),
        future=int(future),
        paths=original,
        alternate=variant,
    )


def examples(s, roots, groups, cfg):
    rows = roots["row"]
    r = np.arange(len(rows))
    win = roots["status"] == 1
    geo, short, long = [
        groups[k]["choice"][rows, 0] for k in ("geometry", "summary", "history")
    ]
    g, a, h = (win[r, idx] for idx in (geo, short, long))
    score = cost_score(roots["j_p"], geo, 2)
    first = score.argmax(1)
    available = ~g & win.any(1)
    masks = {
        "rescue": ~g & ~a & h,
        "loss": g & a & ~h,
        "rank": available & ~win[r, first],
        "cut": available & win[r, first] & (score.max(1) <= 0.04),
    }
    used = set()
    result = []
    for kind, mask in masks.items():
        earlier = (roots["history"][:, :, 7] == 2).any(1)
        valid = np.flatnonzero(mask & earlier)
        i = next(j for j in valid if j not in used)
        used.add(i)
        details, paths, outcomes, pilot = record(part(s, [rows[i]]), cfg)
        for key in ("status", "ticks", "passed", "speed", "shots", "delivered", "work"):
            np.testing.assert_allclose(
                outcomes[key], roots[key][i], rtol=0, atol=1e-9 if key == "speed" else 0
            )
        np.testing.assert_array_equal(pilot.choice, roots["choice"][i])
        np.testing.assert_array_equal(pilot.times, roots["times"][i])
        result.append(
            dict(
                **details,
                kind=kind,
                geometry=int(geo[i]),
                paths=paths,
                initial=int(long[i] if kind in ("rescue", "loss") else first[i]),
                choices={k: int(v["choice"][rows[i], 0]) for k, v in groups.items()},
                probs={
                    k: roots[k + "_p"][i].astype(float).round(8).tolist()
                    for k in ("j", "summary", "history")
                },
            )
        )
    return result


def main():
    torch.set_num_threads(1)
    lock = verify_lock(ROOT)
    audit = json.loads((ROOT / "confirm_audit.json").read_text(encoding="utf8"))
    for key, digest in audit["artifacts"].items():
        if sha(ROOT / key) != digest:
            raise ValueError("changed confirmation evidence")
    s = design()
    _, roots, groups = unpack(ROOT / "confirm_raw.npz", sha(ROOT / "lock.json"), s)
    cfg = lock["cfg"]
    cases = [paired_example(cfg), *examples(s, roots, groups, cfg)]
    latency = json.loads((ROOT / "latency.json").read_text(encoding="utf8"))
    if latency["lock"] != audit["tag"]:
        raise ValueError("controller timing from another study")
    matched = next(
        row
        for row in read_csv("confirm_pairs.csv")
        if row["arm"] == "history" and row["ref"] == "summary"
    )
    payload = dict(
        cases=cases,
        hz=HZ,
        radius=CFG.radius,
        summary=read_csv("confirm_summary.csv"),
        predictive=read_csv("confirm_predictive.csv"),
        ranking=read_csv("confirm_ranking.csv"),
        development=read_csv("j_ranking.csv")[0],
        matched=matched,
        futures={row["source"]: row for row in read_csv("future_gap.csv")},
        latency=latency,
        lock=audit["tag"],
    )
    page = ROOT / "index.html"
    marker = '<script id="experiment" type="application/json">'
    before, tail = page.read_text(encoding="utf8").split(marker)
    after = tail.split("</script>", 1)[1]
    data = json.dumps(
        payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    page.write_text(
        before + marker + data + "</script>" + after, encoding="utf8", newline="\n"
    )
    print("audited viewer layouts", [row["key"] for row in cases], flush=True)


if __name__ == "__main__":
    main()
