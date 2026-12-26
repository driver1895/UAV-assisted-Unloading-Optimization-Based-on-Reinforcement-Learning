"""Paired recurrent PPO runner. CPU simulation and an explicit, optional single CUDA learner."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from ..dynamic.train import atomic
from ..window.score import write
from .spec import (
    ARMS,
    PROFILES,
    SEEDS,
    SOURCE,
    SCHEMA,
    RUN,
    initial,
    weights,
    folder,
    checkpoint,
    sha,
    store,
)
from .world import train_rows, fleet
from .learn import Dual, collect, optimize
from .pilot import network


def device_setup(name):
    torch.set_num_threads(1)
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable; no CPU fallback")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    elif name != "cpu":
        raise ValueError(name)
    torch.use_deterministic_algorithms(True)
    return torch.device(name)


def identity(profile, seed, device):
    here = Path(__file__).parent
    return dict(
        profile=asdict(profile),
        seed=seed,
        device=str(device),
        schema=SCHEMA,
        torch=str(torch.__version__),
        numpy=np.__version__,
        initial=sha(initial(seed)),
        correction=sha(SOURCE / "height.npz"),
        code={
            name: sha(here / (name + ".py"))
            for name in ("train", "spec", "pilot", "world", "learn", "cost")
        },
    )


def export(log, root, seed):
    write(f"train_s{seed}.csv", log, root)


def train_one(
    profile, seed, name="cpu", resume=False, limit=None, root=None, recovery=None
):
    device = device_setup(name)
    if seed not in SEEDS:
        raise ValueError(seed)
    stop = profile.updates if limit is None else limit
    if not 0 < stop <= profile.updates:
        raise ValueError("invalid stop point")
    root = root or folder(profile)
    root.mkdir(parents=True, exist_ok=True)
    dest = (recovery or RUN / profile.name / "recovery") / f"s{seed}.pt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not resume and (dest.exists() or (root / f"train_s{seed}.csv").exists()):
        raise FileExistsError("existing run; use --resume or a separate output folder")
    signature = identity(profile, seed, device)
    torch.manual_seed(491100 + seed)
    models = {k: network(seed).to(device) for k in ARMS}
    optim = {
        k: torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=0.00015)
        for k, m in models.items()
    }
    dual = Dual()
    records = []
    start = 0
    # Creating a Navigator consumes the CPU generator. Restore a saved
    # generator only after constructing every model, including the actor.
    actor = network(seed).eval()
    if resume and dest.exists():
        ck = torch.load(dest, map_location="cpu", weights_only=True)
        if ck["identity"] != signature:
            raise RuntimeError("resume identity mismatch")
        start = ck["step"]
        records = ck["rows"]
        if len(records) != 2 * start or start > stop:
            raise RuntimeError("inconsistent training position")
        for arm in ARMS:
            models[arm].load_state_dict(ck["nets"][arm])
            optim[arm].load_state_dict(ck["opt"][arm])
        dual = Dual(**ck["dual"])
        torch.set_rng_state(ck["rng"])
        if name == "cuda":
            torch.cuda.set_rng_state(ck["cuda_rng"])
        export(records, root, seed)
    elif resume and (root / f"train_s{seed}.csv").is_file():
        raise FileNotFoundError("run records exist without an optimizer checkpoint")
    for step in range(start, stop):
        t0 = perf_counter()
        e = fleet(*train_rows(profile, seed, step))
        env_s = perf_counter() - t0
        for arm in ARMS:
            t = perf_counter()
            model = models[arm]
            if name == "cpu":
                actor = model
            else:
                actor.load_state_dict(model.state_dict())
            rollout, stat = collect(
                e.take(np.arange(e.n)),
                actor,
                np.random.default_rng([49133, seed, step]),
                dual if arm == "R" else None,
            )
            collect_s = perf_counter() - t
            t = perf_counter()
            result = optimize(model, optim[arm], rollout, device)
            update_s = perf_counter() - t
            if arm == "P":
                goal = stat["success"]
            records.append(
                dict(
                    seed=seed,
                    arm=arm,
                    step=step + 1,
                    **stat,
                    **result,
                    env_s=env_s / 2,
                    collect_s=collect_s,
                    update_s=update_s,
                    multiplier=dual.multiplier if arm == "R" else 0.0,
                    eta=dual.eta if arm == "R" else 0.0,
                    peak_bytes=torch.cuda.max_memory_allocated()
                    if name == "cuda"
                    else 0,
                )
            )
        dual.update(stat["success"], goal, stat["quantile"])
        number = step + 1
        if number in profile.checkpoints:
            for k, m in models.items():
                weights(
                    checkpoint(profile, seed, k, number, root),
                    m,
                    k,
                    seed,
                    number,
                    profile,
                )
        if number % 4 == 0 or number == stop or number in profile.checkpoints:
            atomic(
                dict(
                    step=number,
                    rows=records,
                    identity=signature,
                    dual=asdict(dual),
                    nets={k: m.state_dict() for k, m in models.items()},
                    opt={k: o.state_dict() for k, o in optim.items()},
                    rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state() if name == "cuda" else None,
                ),
                dest,
            )
            export(records, root, seed)
            print(
                seed,
                number,
                round(goal, 3),
                round(stat["success"], 3),
                round(dual.multiplier, 3),
                flush=True,
            )
    if stop == profile.updates:
        files = {
            str(
                checkpoint(profile, seed, k, j, root).relative_to(root).as_posix()
            ): sha(checkpoint(profile, seed, k, j, root))
            for k in ARMS
            for j in profile.checkpoints
        }
        store(root / f"trained_s{seed}.json", dict(identity=signature, files=files))
    return records


def worker(args):
    train_one(*args)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--profile", choices=PROFILES, default="smoke")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--until", type=int)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if (
        len(set(args.seeds)) != len(args.seeds)
        or not set(args.seeds) <= set(SEEDS)
        or args.workers < 1
        or (args.device == "cuda" and args.workers > 1)
    ):
        p.error("invalid seeds, or concurrent learners on a single card")
    if args.profile.startswith("card") and args.device != "cuda":
        p.error("card runs require --device cuda")
    if args.profile == "cpu" and args.device != "cpu":
        p.error("CPU study must run unchanged")
    recovery = args.output / "recovery" if args.output else None
    todo = [
        (
            PROFILES[args.profile],
            s,
            args.device,
            args.resume,
            args.until,
            args.output,
            recovery,
        )
        for s in args.seeds
    ]
    if args.workers == 1:
        for job in todo:
            worker(job)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(worker, todo))


if __name__ == "__main__":
    main()
