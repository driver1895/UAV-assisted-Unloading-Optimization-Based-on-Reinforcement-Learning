"""Paired causal timing probes. See results43/intervention.md for the estimands."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace, fields
from pathlib import Path
import numpy as np
import torch
from .scene import cases, HZ, STRIDE
from .study import primary, ROOT
from .policy import Pilot, load_model, Decision
from .env import Fleet
from .train import write_csv
from .evaluate import compressed


def anchors(cs, model, engine, *, schedule="learned", at_decision=None):
    fleet = Fleet(cs, engine, model.spatial)
    pilot = Pilot(model, schedule=schedule)
    unselected = np.ones(len(cs), bool)
    states = []
    found = []
    hidden = []
    while np.any(unselected & (fleet.status == 0)):
        o = fleet.observe()
        valid = (
            unselected
            & o.eligible
            & o.known
            & (o.dist >= 2.5)
            & (o.dist <= 5.5)
            & fleet.ready()
            & (fleet.stable >= 1)
        )
        if at_decision is not None:
            valid = unselected & o.eligible & (fleet.decisions == at_decision)
        k = np.flatnonzero(valid)
        if len(k):
            found.extend(k.tolist())
            states.append(fleet.take(k))
            hidden.append(pilot.hidden[:, k].clone())
            unselected[k] = False
        if not np.any(unselected & (fleet.status == 0)):
            break
        d = pilot.decide(o)
        fleet.step(d.cmd, d.slots)
    if not states:
        return None, None, np.array([], int)
    base = states[0]
    for owner, parts in [(base, states), (base.track, [s.track for s in states])]:
        for name, item in vars(owner).items():
            if isinstance(item, np.ndarray):
                setattr(owner, name, np.concatenate([getattr(v, name) for v in parts]))
    base.cases = [c for s in states for c in s.cases]
    base.n = len(found)
    policy = Pilot(model, schedule=schedule)
    policy.hidden = torch.cat(hidden, 1)
    return base, policy, np.asarray(found)


def utility(row):
    return row["success"] - 0.3 * row["unsafe"] - 0.01 * row["cost"]


def interact(rows):
    early, late, slow_early, slow_late = rows
    d0 = round(utility(early) - utility(late), 8)
    d1 = round(utility(slow_early) - utility(slow_late), 8)
    s0 = early["success"] - late["success"]
    s1 = slow_early["success"] - slow_late["success"]
    return dict(
        full=int(all(r["window_complete"] for r in rows)),
        pairs=sum(
            rows[i]["window_complete"] * rows[i + 1]["window_complete"] for i in (0, 2)
        ),
        same_spend=int(len({r["shots"] for r in rows}) == 1),
        same_busy=int(len({r["busy"] for r in rows}) == 1),
        normal=d0,
        slow=d1,
        interaction=round(d1 - d0, 8),
        material=int(max(abs(d0), abs(d1)) >= 0.005),
        reversal=int(d0 * d1 < 0 and min(abs(d0), abs(d1)) >= 0.005),
        binary_flip=int(s0 * s1 < 0),
        binary_change=int(s0 != 0 or s1 != 0),
        benefit=(abs(d0) + abs(d1)) * 0.25,
    )


def window_obs(o, reserve, aligned):
    kwargs = dict(eligible=np.zeros(len(o.time), bool))
    if aligned:
        kwargs.update(
            left=reserve, busy=np.zeros_like(o.busy), elapsed=np.zeros_like(o.elapsed)
        )
    return replace(o, **kwargs)


def paired_decide(pilots, o):
    # Identical states in different SIMD lanes need not round identically. Keep both
    # alternatives at the same batch offset in two separate, equally shaped calls.
    k = np.flatnonzero(o.fresh)
    decisions = []
    for arm, pilot in enumerate(pilots):
        args = {
            field.name: getattr(o, field.name)[arm::2].copy()
            for field in fields(o)
            if field.name != "volume"
        }
        obs = replace(
            o, **args, volume=None if o.volume is None else o.volume[k % 2 == arm]
        )
        decisions.append(pilot.decide(obs))
    parts = {}
    for field in fields(Decision):
        a, b = [getattr(d, field.name) for d in decisions]
        result = np.empty((2 * len(a), *a.shape[1:]), dtype=a.dtype)
        result[::2], result[1::2] = a, b
        parts[field.name] = result
    return Decision(**parts)


def branch(base, policy, kind, recorder=None):
    if kind not in ("aligned", "total", "blind"):
        raise ValueError(kind)
    indices = np.repeat(np.arange(base.n), 4)
    e = base.take(indices)
    pilots = [policy.take(indices[i::2]) for i in range(2)]
    late = np.arange(e.n) % 2
    slow = np.arange(e.n) % 4 >= 2
    reserve = e.budget - e.spent - 1
    tick = e.ticks.copy()
    exposure = np.full(e.n, -1)
    done = np.zeros(e.n, int)
    diff = np.zeros(e.n, int)
    step = 0
    while (e.status == 0).any():
        if step == 16 and kind == "blind":
            # On a failed shutter attempt no frame was consumed. Only in the blind
            # placebo test, retire that unused reservation from the remaining quota.
            # Keep physical shots, deliveries, and service times separately intact.
            retire = (exposure < 0).astype(np.int32)
            e.budget -= retire
        o = e.observe()
        if step >= 16 and kind == "blind":
            o = replace(o, budget=base.budget[indices])
        force = None
        mask = None
        if step < 16:
            o = window_obs(o, reserve, kind != "total")
            force = (step == late * 8).astype(int)
            mask = np.full(e.n, kind == "blind")
        d = paired_decide(pilots, o)
        if step < 8:
            d.cmd[slow, 0] *= 0.5
        shot, delivered = e.step(d.cmd, d.slots, force=force, mask=mask)
        if step < 16:
            exposure[shot] = step * STRIDE
            done += delivered
            if np.any(done > 1):
                raise AssertionError(
                    "more than one delivered frame inside a service window"
                )
        if recorder is not None:
            recorder(e, o, d, shot, delivered, step)
        if kind == "blind":
            # Use absolute simulation ticks, not "next decision index".
            for a in (d.cmd, e.pose, e.ticks, e.status, e.track.pos, e.track.beta):
                if not np.array_equal(a[::2], a[1::2]):
                    raise AssertionError(f"blind branches diverged at step {step}")
            if not torch.equal(pilots[0].hidden, pilots[1].hidden):
                raise AssertionError("hidden state leak")
        # Track the first time the two timing choices change a control command.
        distance = np.linalg.norm(d.cmd[::2] - d.cmd[1::2], axis=1)
        new = (diff[::2] == 0) & (distance > 1e-5) & o.active[::2] & o.active[1::2]
        diff[np.repeat(new, 2)] = step + 1
        step += 1
    if np.any((exposure != -1) & (exposure != late * 80)):
        raise AssertionError("incorrect exposure tick")
    return [
        dict(
            kind=kind,
            anchor=tick[i] / HZ,
            slow=int(slow[i]),
            late=int(late[i]),
            window_tick=exposure[i],
            window_complete=done[i],
            placebo_retired=int(kind == "blind" and exposure[i] < 0),
            first_change=(diff[i] - 1) * STRIDE / HZ if diff[i] else None,
            branch_steps=r["steps"] - int(tick[i] // STRIDE),
            **r,
        )
        for i, r in enumerate(e.metrics())
    ]


def batch(args):
    root, cs, engine = args
    torch.set_num_threads(1)
    model = load_model(root / "models/joint/s0/policy.pt")
    state, pilot, indices = anchors(cs, model, engine)
    absent = set(range(len(cs))) - set(indices)
    records = []
    outcomes = []
    if len(indices):
        o = state.observe()
        for kind in ("aligned", "total", "blind"):
            rows = branch(state, pilot, kind)
            outcomes += rows
            for k, j in enumerate(indices):
                c = cs[j]
                records.append(
                    dict(
                        uid=c.uid,
                        seed=c.seed,
                        family=c.family,
                        delay=c.delay,
                        budget=c.budget,
                        kind=kind,
                        eligible=1,
                        anchor=o.time[k],
                        distance=o.dist[k],
                        remaining=o.left[k],
                        eta=o.eta[k],
                        vz=o.vel[k, 2],
                        sigma=o.sigma[k, 1],
                        **interact(rows[4 * k : 4 * k + 4]),
                    )
                )
    for j in sorted(absent):
        c = cs[j]
        for kind in ("aligned", "total", "blind"):
            records.append(
                dict(
                    uid=c.uid,
                    seed=c.seed,
                    family=c.family,
                    delay=c.delay,
                    budget=c.budget,
                    kind=kind,
                    eligible=0,
                )
            )
    return records, outcomes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--engine", choices=["auto", "native", "python"], default="auto"
    )
    a = parser.parse_args()
    cs = primary(15001, 250) + [
        c for b in (8, 12) for c in cases(15001, 250, ("frozen",), budget=b)
    ]
    tasks = [(a.out, cs[i : i + 64], a.engine) for i in range(0, len(cs), 64)]
    records = []
    outcomes = []
    with ProcessPoolExecutor(a.workers) as pool:
        for k, (r, rows) in enumerate(pool.map(batch, tasks)):
            records += r
            outcomes += rows
            if k % 5 == 0:
                print(k + 1, len(tasks), len(outcomes), flush=True)
    assert len(records) == 3 * len(cs)
    write_csv(a.out / "anchors.csv", records)
    compressed(a.out / "branches.csv.gz", outcomes)


if __name__ == "__main__":
    main()
