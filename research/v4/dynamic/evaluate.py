"""Evaluate frozen models, open-loop matched scheduling, and independent composition."""

import argparse
import csv
import gzip
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import torch
from .campaign import VARIANTS, SEEDS
from .study import ROOT, evaluate, suite
from .policy import Pilot, load_model
from .train import write_csv

SPLITS = ("main", "static", "switch", "jitter", "server")
CORE = (
    "joint",
    "motion",
    "sense",
    "geometry",
    "combined",
    "warm",
    "joint_rule",
    "rule_joint",
    "shuffled",
)
REFERENCES = {
    "track": ("track", "predict"),
    "fixed": ("wait600", "predict"),
    "level": ("track", "level"),
    "hold": ("track", "hold"),
    "linear": ("track", "linear"),
    "budget": ("budget", "predict"),
    "deadline": ("deadline", "predict"),
}


def read_csv(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def compressed(path, rows):
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def archive(source, dest):
    logs = []
    for seed in SEEDS:
        for kind, options in VARIANTS.items():
            src = source / kind / f"s{seed}"
            directory = dest / "models" / kind / f"s{seed}"
            directory.mkdir(parents=True, exist_ok=True)
            rows = read_csv(src / "train.csv")
            assert len(rows) == 85 and int(rows[-1]["update"]) == 80
            assert all(
                np.isfinite(float(row["loss"])) and float(row["parity"]) < 0.001
                for row in rows[5:]
            )
            logs.extend(dict(model=kind, train=seed, **r) for r in rows)
            for filename in (
                ["policy.pt", "warm.pt"] if kind == "joint" else ["policy.pt"]
            ):
                meta = torch.load(src / filename, map_location="cpu", weights_only=True)
                expected = 0 if filename == "warm.pt" else 80
                config = meta["config"]
                assert config["seed"] == seed and meta["update"] == expected
                for k, v in dict(
                    spatial=True, schedule="learned", motion="learned"
                ).items():
                    assert config[k] == options.get(k, v)
                assert all(torch.isfinite(x).all() for x in meta["model"].values())
                shutil.copyfile(src / filename, directory / filename)
    write_csv(dest / "training.csv", logs)
    print(
        "archived",
        len(logs),
        "batches",
        sum(int(r["steps"]) for r in logs if r["kind"] == "ppo"),
        "PPO steps",
        flush=True,
    )


class CombinedPilot:
    """Separate state encoders. Motion sees the actual reservation of the sensing policy."""

    spatial = True

    def __init__(self, models):
        self.sense = Pilot(models["sense"], motion="predict")
        self.mover = Pilot(models["motion"], schedule="track")

    def decide(self, o, override=None):
        decision = self.sense.decide(o, override)
        return self.mover.decide(o, decision.slots)


def models_for(root, seed):
    folder = root / "models"
    models = {k: load_model(folder / k / f"s{seed}" / "policy.pt") for k in VARIANTS}
    models["warm"] = load_model(folder / "joint" / f"s{seed}" / "warm.pt")
    return models


def policy(models, arm):
    if arm in REFERENCES:
        return Pilot(None, *REFERENCES[arm])
    if arm == "combined":
        return CombinedPilot(models)
    if arm in ("motion", "joint_rule"):
        return Pilot(models["motion" if arm == "motion" else "joint"], schedule="track")
    if arm in ("sense", "rule_joint"):
        return Pilot(models["sense" if arm == "sense" else "joint"], motion="predict")
    return Pilot(models["joint" if arm == "shuffled" else arm])


def shuffle_plans(cs, plans, seed):
    """Derange across layouts inside family x delay x budget x jitter.

    Repeat the donor's complete sequence if the recipient survives longer.
    """
    groups = defaultdict(list)
    out = np.zeros_like(plans)
    donor = np.empty(len(cs), int)
    rng = np.random.default_rng([4303, seed])
    for i, c in enumerate(cs):
        groups[c.family, c.delay, c.budget, c.jitter].append(i)
    for group in groups.values():
        ids = rng.permutation(group)
        if len(ids) < 2:
            raise ValueError("need at least two distinct layouts per stratum")
        for i, j in zip(ids, np.roll(ids, 1)):
            assert cs[i].seed != cs[j].seed
            slots = plans[j, plans[j] >= 0]
            if not len(slots):
                raise RuntimeError("empty donor plan")
            donor[i] = j
            out[i] = np.resize(slots, out.shape[1])
    return out, donor


def worker(args):
    root, split, seed, engine = args
    torch.set_num_threads(1)
    cs = suite(split)
    models = models_for(root, seed) if seed >= 0 else {}
    records = []
    source = None
    arms = CORE if seed >= 0 else tuple(REFERENCES)
    for name in arms:
        overrides = donors = None
        if name == "shuffled":
            overrides, donors = shuffle_plans(cs, source, seed)
        rows, plans = evaluate(
            cs,
            None,
            engine=engine,
            script=overrides,
            factory=lambda: policy(models, name),
        )
        if name == "joint":
            source = plans
        for i, row in enumerate(rows):
            seq = plans[i, plans[i] >= 0]
            records.append(
                dict(
                    split=split,
                    model=name,
                    train=seed,
                    donor="" if donors is None else cs[donors[i]].uid,
                    plan="".join(str(v) for v in seq),
                    **row,
                )
            )
    file = root / "raw" / f"{split}_{seed}.csv.gz"
    compressed(file, records)
    return split, seed, len(records)


def collect_results(root, split):
    rows = []
    for s in (-1, *SEEDS):
        rows.extend(read_csv(root / "raw" / f"{split}_{s}.csv.gz"))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--engine", choices=["auto", "native", "python"], default="auto"
    )
    parser.add_argument("--splits", nargs="+", default=SPLITS, choices=SPLITS)
    parser.add_argument("--resume", action="store_true")
    a = parser.parse_args()
    torch.set_num_threads(1)
    (a.out / "raw").mkdir(parents=True, exist_ok=True)
    if a.source:
        archive(a.source, a.out)
    tasks = [
        (a.out, split, seed, a.engine)
        for split in a.splits
        for seed in (-1, *SEEDS)
        if not (a.resume and (a.out / "raw" / f"{split}_{seed}.csv.gz").exists())
    ]
    with ProcessPoolExecutor(a.workers) as pool:
        for future in as_completed([pool.submit(worker, task) for task in tasks]):
            print("completed", *future.result(), flush=True)


if __name__ == "__main__":
    main()
