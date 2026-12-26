"""Fresh 4.9J closed-loop CPU confirmation without an enumerated action tree."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from ..approach.spec import save
from ..braking.safety import terminal
from ..conditional.spec import store
from ..timing.experiment import METRICS
from ..twostep.live import Navigator, fly
from ..twostep.metrics import NAMES, aggregate, interval
from ..twostep.policy import DIMS
from ..twostep.world import BLOCK, LAB, PANELS, SERVICE, environment, part, sha
from ..window.score import write
from .develop import ROOT, verify
from .policy import GeometryFallback, load_models

FIRST = 55000001
N = 3840
ARMS = ("geometry", "zero", "selected")
PAIRS = (("selected", "geometry"), ("zero", "geometry"), ("selected", "zero"))
FIELDS = (*METRICS, "choice", "times")


def design():
    """Reuse the queue law and panel balancing with a fresh layout namespace."""
    rng = np.random.default_rng([49601, FIRST])
    order = np.concatenate([rng.permutation(BLOCK) for _ in range(N // BLOCK)])
    sampled = rng.integers(len(SERVICE), size=(N, 8))
    refresh = rng.random(sampled.shape) >= 0.8
    last = np.maximum.accumulate(refresh * np.arange(8), axis=1)
    return dict(
        keys=FIRST + np.arange(N),
        panels=np.array(PANELS)[order // 4 % len(PANELS)],
        codes=order % 4,
        budget=np.full(N, 8),
        plan=SERVICE[np.take_along_axis(sampled, last, axis=1)],
    )


def flight(e, cfg, arm, models, threshold):
    if arm == "geometry":
        outcomes, pilot = fly(e, "geometry", 0, cfg)
    else:
        pilot = Navigator(e.n, GeometryFallback(cfg, models, threshold))
        while np.any(e.status == 0):
            e.step(*pilot.step(e.observe()))
        mission = terminal(e)
        outcomes = {key: mission[key] for key in METRICS}
    return dict(**outcomes, choice=pilot.choice, times=pilot.times)


def audit(groups, n):
    for arm, values in groups.items():
        choice, times = values["choice"], values["times"]
        if (
            choice.shape != (n, len(DIMS))
            or times.shape != choice.shape
            or any(values[key].shape != (n,) for key in METRICS)
        ):
            raise ValueError(f"bad {arm} flight dimensions")
        reached = choice >= 0
        if (
            np.any(choice < -1)
            or np.any(choice >= DIMS)
            or np.any(times < -1)
            or not np.array_equal(reached, times >= 0)
            or np.any(reached[:, 1:] & ~reached[:, :-1])
            or np.any(reached[:, 1:] & (times[:, 1:] <= times[:, :-1]))
            or np.any(times > values["ticks"][:, None])
        ):
            raise ValueError(f"invalid {arm} decision reach or time")
    matches = {}
    root_time = groups["geometry"]["times"][:, 0]
    for a, b in combinations(ARMS, 2):
        left, right = groups[a], groups[b]
        np.testing.assert_array_equal(left["times"][:, 0], root_time)
        np.testing.assert_array_equal(right["times"][:, 0], root_time)
        same = left["choice"][:, 0] == right["choice"][:, 0]
        for key in FIELDS:
            np.testing.assert_array_equal(
                left[key][same], right[key][same], err_msg=f"{a} vs {b}: {key}"
            )
        matches[f"{a}_{b}"] = int(same.sum())
    return matches


def unpack(raw):
    return {arm: {key: raw[f"{arm}_{key}"] for key in FIELDS} for arm in ARMS}


def read_block(path, tag, block):
    with np.load(path, allow_pickle=False) as data:
        if data["tag"].item() != tag:
            raise ValueError(f"unmatched confirmation lock in {path}")
        for key, expected in block.items():
            np.testing.assert_array_equal(data[key], expected, err_msg=str(path))
        groups = unpack(data)
    audit(groups, len(block["keys"]))
    return groups


def worker_init(output):
    torch.set_num_threads(1)
    global worker_models
    worker_models = load_models(output)


def collect(job):
    path, tag, block, cfg, threshold = job
    if not path.exists():
        pristine = environment(block)
        lane = np.arange(pristine.n)
        groups = {
            arm: flight(
                pristine.take(lane),
                cfg,
                arm,
                worker_models,
                threshold if arm == "selected" else 0.0,
            )
            for arm in ARMS
        }
        audit(groups, pristine.n)
        save(
            path,
            tag=tag,
            **block,
            **{
                f"{arm}_{key}": v
                for arm, fields in groups.items()
                for key, v in fields.items()
            },
        )
    return path


def summary(groups, lock):
    n = len(groups["geometry"]["status"])
    reference = groups["geometry"]["choice"]
    triggered = int((reference[:, 0] >= 0).sum())
    measures, _ = aggregate({arm: [groups[arm]] for arm in ARMS})
    rows = []
    for arm in ARMS:
        choice = groups[arm]["choice"]
        changes = int((choice[:, 0] != reference[:, 0]).sum())
        rows.append(
            dict(
                arm=arm,
                threshold={"geometry": "", "zero": 0.0, "selected": lock["threshold"]}[
                    arm
                ],
                n=n,
                triggers=triggered,
                last_appointments=int((choice[:, 1] >= 0).sum()),
                usable_updates=int((choice[:, 2] >= 0).sum()),
                interventions=changes,
                intervention_rate=changes / n,
                conditional_intervention_rate=changes / triggered if triggered else 0.0,
                **dict(zip(NAMES, measures[arm][0], strict=True)),
            )
        )
    pairs = []
    for arm, ref in PAIRS:
        wins = groups[arm]["status"] == 1
        baseline = groups[ref]["status"] == 1
        gains, losses = int((wins & ~baseline).sum()), int((baseline & ~wins).sum())
        delta = interval(measures[arm] - measures[ref])
        np.testing.assert_allclose(
            delta["success"] * n, gains - losses, rtol=0, atol=1e-9
        )
        collision_gate = bool(delta["collision_hi"] <= 0)
        primary = (arm, ref) == PAIRS[0]
        pairs.append(
            dict(
                arm=arm,
                ref=ref,
                gains=gains,
                losses=losses,
                **delta,
                collision_gate=collision_gate,
                primary=primary,
                dev_pass=lock["dev_pass"],
                accepted=bool(
                    primary and lock["dev_pass"] and delta["gate"] and collision_gate
                ),
            )
        )
    return rows, pairs


def confirm(output, workers):
    output = output.resolve()
    lock = verify(output)
    source = sha(Path(__file__))
    content = json.dumps(
        dict(lock=lock, confirm=source), sort_keys=True, allow_nan=False
    )
    tag = sha256(content.encode("utf8")).hexdigest()
    local = LAB / "runs/49j" if output == ROOT.resolve() else output / "shards"
    inputs = design()
    jobs = [
        (
            local / tag / f"{i:02}.npz",
            tag,
            part(inputs, slice(i * BLOCK, (i + 1) * BLOCK)),
            lock["cfg"],
            lock["threshold"],
        )
        for i in range(N // BLOCK)
    ]
    missing = [job for job in jobs if not job[0].exists()]
    if missing:
        with ProcessPoolExecutor(
            workers, initializer=worker_init, initargs=(output,)
        ) as pool:
            for i, _ in enumerate(pool.map(collect, missing), 1):
                print(
                    f"confirmation blocks finished {len(jobs) - len(missing) + i}/{len(jobs)}",
                    flush=True,
                )
    blocks = [read_block(path, tag, block) for path, _, block, _, _ in jobs]
    groups = {
        arm: {key: np.concatenate([b[arm][key] for b in blocks]) for key in FIELDS}
        for arm in ARMS
    }
    same = audit(groups, N)
    rows, pairs = summary(groups, lock)
    if verify(output) != lock or sha(Path(__file__)) != source:
        raise ValueError("confirmation lock changed during execution")
    save(
        output / "confirm_raw.npz",
        tag=tag,
        **inputs,
        **{
            f"{arm}_{key}": v
            for arm, fields in groups.items()
            for key, v in fields.items()
        },
    )
    write("confirm_summary.csv", rows, output)
    write("confirm_pairs.csv", pairs, output)
    store(
        output / "confirm_audit.json",
        dict(
            tag=tag,
            layouts=N,
            blocks=len(jobs),
            same_first_action=same,
            first_trigger_times_match=True,
            reachable_stage_times_valid=True,
            same_start_paths_and_outcomes_match=True,
            accepted=pairs[0]["accepted"],
            artifacts={
                name: sha(output / name)
                for name in (
                    "confirm_raw.npz",
                    "confirm_summary.csv",
                    "confirm_pairs.csv",
                )
            },
        ),
    )
    print(
        f"confirmation audited {N} layouts; primary accepted={pairs[0]['accepted']}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    confirm(args.output, args.workers)
