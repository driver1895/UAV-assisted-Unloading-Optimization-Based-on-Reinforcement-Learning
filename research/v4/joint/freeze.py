"""Fail closed on altered CPU checkpoints and incomplete factorial controls."""

import argparse
import csv
import json
from pathlib import Path
from shutil import copyfile
import numpy as np
import torch
from ..conditional.metrics import summary
from ..conditional.spec import store, initial
from ..conditional.improve import verify
from ..conditional.factor import verify as verify_probability
from ..window.score import write
from .spec import ROOT, RUN, SEEDS, COHORTS, sha, inherited
from .cohort import jobs, read, join, verify_lock
from .flight import ARMS, SOURCES, load
from .train import at, TRAIN_ARMS, identity

BASE = ROOT.parents[1]


def entries():
    files = [
        ROOT / f
        for f in (
            "protocol.md",
            "design.md",
            "analysis.md",
            "forecast.pt",
            "timing.pt",
            "reliability.pt",
            "dev.csv",
            "screen.csv",
            "train.csv",
            "cal_pairs.csv",
        )
    ]
    files.extend(
        Path(__file__).parent / f"{m}.py"
        for m in (
            "__init__",
            "spec",
            "policy",
            "memory",
            "learn",
            "predict",
            "screen",
            "cohort",
            "collect",
            "train",
            "world",
            "flight",
            "fit",
            "risk",
            "fit_risk",
            "online",
            "reliability",
            "freeze",
        )
    )
    files.extend(
        ROOT.parent / f
        for f in (
            "results43/height.npz",
            "results49c/motion_lock.json",
            "results49c/gate/locked.json",
            "results49c/improvement/locked.json",
            "results49c/probability/locked.json",
        )
    )
    for s in SEEDS:
        files.extend([initial(s), inherited(s)])
        files.extend(at(SOURCES, s, a, 96) for a in TRAIN_ARMS)
    for name in ("dynamic", "conditional", "window"):
        here = Path(__file__).parents[1] / name
        files.extend(here.glob("*.py"))
        files.extend(here.glob("*.cpp"))
    return {p.relative_to(BASE).as_posix(): sha(p) for p in sorted(files)}


def prepare():
    if (ROOT / "lock.json").exists():
        raise FileExistsError("already locked")
    torch.set_num_threads(1)
    verify()
    verify_probability()
    logs = []
    for s in SEEDS:
        for a in TRAIN_ARMS:
            path = at(RUN / "cpu", s, a, 96)
            ck = torch.load(path, map_location="cpu", weights_only=True)
            if ck["identity"] != identity(s, a, "cpu", "cpu") or ck["step"] != 96:
                raise ValueError("training dependency drift")
            target = at(SOURCES, s, a, 96)
            target.parent.mkdir(exist_ok=True, parents=True)
            if target.exists() and sha(path) != sha(target):
                raise FileExistsError("export drift")
            if not target.exists():
                copyfile(path, target)
            with (path.parent / (a + ".csv")).open(encoding="utf8") as fp:
                rows = list(csv.DictReader(fp))
            for i, t in enumerate(rows):
                if (t["arm"], int(t["seed"]), int(t["step"])) != (a, s, i + 1):
                    raise ValueError("log identity")
            if (
                len(rows) != 96
                or max(float(t["parity"]) for t in rows) > 1e-3
                or not np.isfinite(
                    [[float(v) for k, v in t.items() if k != "arm"] for t in rows]
                ).all()
            ):
                raise ValueError("invalid training")
            logs.extend(rows)
            for name, w in load(s, a).state_dict().items():
                if (a == "S" and name.startswith("fast")) or (
                    a == "M" and name.startswith("slow")
                ):
                    if not torch.equal(w, load(s, "B").state_dict()[name]):
                        raise RuntimeError("factor contamination")
    write("train.csv", logs, ROOT)
    rows = []
    for a, step in [(arm, 96) for arm in ARMS] + [("J", 32), ("J", 64)]:
        data = join(read(g, a, step) for g in jobs("dev"))
        values = summary(data)
        diff = data["bc_diff"].sum() / data["events"].sum()
        rmse = np.sqrt(data["sq"].sum() / data["steps"].sum())
        if (diff > 0) != (a in ("J", "S")) or (rmse > 1e-7) != (a in ("J", "M")):
            raise RuntimeError("degenerate or contaminated factor")
        rows.append(
            dict(
                arm=a,
                step=step,
                success=values["success"],
                risk=values["risk"],
                timeout=values["timeout"],
                shots=values["shots"],
                busy_s=values["busy_s"],
                n=values["n"],
                change=diff if a in "BSMJ" else "",
                rms_motion=rmse if a in "BSMJ" else "",
            )
        )
        print(
            a,
            step,
            round(values["success"], 4),
            round(values["risk"], 4),
            round(diff, 4),
            round(rmse, 4),
        )
    write("dev.csv", rows, ROOT)


def lock():
    if (ROOT / "lock.json").exists():
        raise FileExistsError("already locked")
    if any((RUN / k).exists() for k in ("test", "stream")):
        raise RuntimeError("evaluation directory already exists")
    store(
        ROOT / "lock.json",
        dict(
            version="cpu49d",
            step=96,
            arms=list(ARMS),
            seeds=list(SEEDS),
            cohorts=COHORTS,
            files=entries(),
        ),
    )


def check():
    c = verify_lock()
    if (
        c["files"] != entries()
        or c["step"] != 96
        or c["arms"] != list(ARMS)
        or c["seeds"] != list(SEEDS)
        or c["cohorts"] != json.loads(json.dumps(COHORTS))
    ):
        raise ValueError("invalid lock schema")
    verify()
    verify_probability()
    print("verified", len(c["files"]), "inputs")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("prepare", "lock", "check"))
    mode = p.parse_args().mode
    if mode == "prepare":
        prepare()
    else:
        if mode == "lock":
            lock()
        check()
