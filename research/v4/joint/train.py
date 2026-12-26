"""Reproducible CPU flight actors with optional CUDA learning and safe episode-boundary resume."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from ..dynamic.train import atomic
from ..conditional.train import device_setup
from ..conditional.spec import SOURCE, store
from ..window.score import write
from .spec import RUN, SEEDS, sha, inherited, assign
from .world import fleet
from .policy import Heads
from .learn import collect, optimizer, update
from .predict import WEIGHTS, IMITATION

PROFILES = {
    "smoke": (449601, 32, (1, 2)),
    "cpu": (425001, 128, (32, 64, 96)),
    "card_smoke": (984001, 384, (1, 2, 4)),
    "card": (910001, 384, (64, 128, 192)),
}
TRAIN_ARMS = ("S", "M", "J")
VERSION = "aeronav49d-joint-v1"


def identity(seed, arm, profile, device):
    here = Path(__file__).parent
    files = [
        here / (x + ".py")
        for x in ("train", "policy", "memory", "learn", "predict", "spec", "world")
    ]
    files += [WEIGHTS, IMITATION, inherited(seed), SOURCE / "height.npz"]
    parent = here.parent
    files += [
        parent / (x + ".py")
        for x in (
            "dynamic/learning",
            "dynamic/inputs",
            "conditional/pilot",
            "conditional/world",
            "dynamic/env",
            "dynamic/policy",
            "dynamic/vision",
            "dynamic/reflection",
            "conditional/cost",
            "conditional/learn",
            "conditional/train",
            "window/world",
        )
    ]
    return dict(
        version=VERSION,
        seed=seed,
        arm=arm,
        profile=profile,
        device=str(device),
        torch=str(torch.__version__),
        numpy=np.__version__,
        files={p.relative_to(parent.parent).as_posix(): sha(p) for p in files},
    )


def at(root, seed, arm, step):
    return root / f"s{seed}" / f"{arm}_{step}.pt"


def train_one(profile, seed, arm, device="cpu", resume=False, limit=None, folder=None):
    if seed not in SEEDS or arm not in TRAIN_ARMS:
        raise ValueError("unknown training arm")
    dev = device_setup(device)
    first, batch, levels = PROFILES[profile]
    end = levels[-1] if limit is None else limit
    if not 0 < end <= levels[-1]:
        raise ValueError(end)
    root = folder or RUN / profile
    slot = root / f"s{seed}"
    slot.mkdir(parents=True, exist_ok=True)
    path = slot / (arm + "_resume.pt")
    signature = identity(seed, arm, profile, dev)
    torch.manual_seed(490400 + seed)
    learner = Heads(seed).activate(arm).to(dev)
    opt = optimizer(learner)
    actor = learner if device == "cpu" else Heads(seed).eval()
    start = 0
    log = []
    if path.exists():
        if not resume:
            raise FileExistsError("use --resume or a separate folder")
        data = torch.load(path, weights_only=True, map_location="cpu")
        start = data["step"]
        log = data["log"]
        if data["identity"] != signature or len(log) != start or start > end:
            raise RuntimeError("checkpoint identity or range mismatch")
        learner.load_state_dict(data["heads"])
        opt.load_state_dict(data["optimizer"])
    elif (slot / (arm + ".csv")).exists():
        raise FileNotFoundError("missing recovery state")
    for i in range(start, end):
        t = perf_counter()
        if device != "cpu":
            actor.load_state_dict(learner.state_dict())
        keys = first + i * batch + np.arange(batch)
        e = fleet(*assign(keys, seed, i))
        env = perf_counter()
        rollout, s = collect(e, seed, actor, np.random.default_rng([49044, seed, i]))
        r = perf_counter()
        m = update(learner, opt, rollout, dev, arm)
        now = perf_counter()
        step = i + 1
        log.append(
            dict(
                seed=seed,
                arm=arm,
                step=step,
                **s,
                **m,
                env_s=env - t,
                collect_s=r - env,
                update_s=now - r,
                peak_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else 0,
            )
        )
        if step in levels or step == end or step % 4 == 0:
            record = dict(
                identity=signature,
                step=step,
                heads={k: v.detach().cpu() for k, v in learner.state_dict().items()},
            )
            atomic(dict(**record, optimizer=opt.state_dict(), log=log), path)
            if step in levels:
                atomic(record, at(root, seed, arm, step))
            write(arm + ".csv", log, slot)
            if step % 16 == 0 or step == end:
                print(
                    profile,
                    seed,
                    arm,
                    step,
                    "success",
                    round(s["success"], 3),
                    "kl",
                    round(m["fast_kl"], 4),
                    round(m["slow_kl"], 4),
                    "seconds",
                    round(now - t, 2),
                    flush=True,
                )
    store(slot / (arm + ".json"), signature)
    return log


def task(args):
    return len(train_one(*args))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=PROFILES, default="smoke")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--arms", nargs="+", choices=TRAIN_ARMS, default=["J"])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=1)
    a = parser.parse_args()
    if a.device == "cuda" and a.workers != 1:
        parser.error("one learner per card")
    if len(set(a.seeds)) != len(a.seeds) or len(set(a.arms)) != len(a.arms):
        parser.error("duplicate jobs")
    jobs = [
        (a.profile, s, r, a.device, a.resume, a.limit) for r in a.arms for s in a.seeds
    ]
    if a.workers == 1:
        for job in jobs:
            task(job)
    else:
        with ProcessPoolExecutor(a.workers) as pool:
            list(pool.map(task, jobs))


if __name__ == "__main__":
    main()
