"""CPU training for phase 4. Save optimizer+RNG atomically at complete episode batches."""

import argparse
import csv
from pathlib import Path
from time import perf_counter
import torch
import numpy as np
from .scene import Case, cases
from .env import Fleet
from .policy import Navigator, Pilot
from .learning import collect, imitate, ppo


def sample(seed, update, n):
    rng = np.random.default_rng([430, seed, update])
    pop = rng.integers(3000, 10000, size=n)
    kinds = rng.choice(["frozen", "lift", "sway"], size=n, p=[0.15, 0.35, 0.50])
    return [
        Case(int(i), str(f), int(d), int(b))
        for i, f, d, b in zip(
            pop, kinds, rng.choice([100, 300], n), rng.choice([8, 12], n)
        )
    ]


def validate(model, engine, schedule, motion):
    cs = [c for cap in (8, 12) for c in cases(2201, 12, ("lift", "sway"), budget=cap)]
    e = Fleet(cs, engine, model.spatial)
    p = Pilot(model, schedule, motion)
    while (e.status == 0).any():
        d = p.decide(e.observe())
        e.step(d.cmd, d.slots)
    return dict(
        validation=int((e.status == 1).sum()), val_busy=float(e.work.mean() / 200)
    )


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        writer.writeheader()
        writer.writerows(rows)


def atomic(data, path):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def run(
    root,
    seed=0,
    n=96,
    updates=80,
    resume=False,
    spatial=True,
    engine="auto",
    schedule="learned",
    motion="learned",
    warm=5,
    bc_epochs=6,
    lr=0.00028,
    validate_every=16,
):
    if motion != "learned" and schedule != "learned":
        raise ValueError("choose at least one trainable head")
    torch.set_num_threads(1)
    torch.manual_seed(43000 + seed)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    state = root / "state.pt"
    config = dict(
        seed=seed,
        batch=n,
        spatial=spatial,
        schedule=schedule,
        motion=motion,
        warm=warm,
        bc_epochs=bc_epochs,
        lr=lr,
    )
    if state.exists() and not resume:
        raise FileExistsError("use a new directory or --resume")
    net = Navigator(spatial)
    log = []
    start = 0
    if resume:
        saved = torch.load(state, map_location="cpu", weights_only=True)
        if config != saved["config"]:
            raise ValueError("resume config mismatch")
        net.load_state_dict(saved["model"])
        log = saved["log"]
        start = saved["update"]
        torch.set_rng_state(saved["rng"])
    else:
        optimizer = torch.optim.Adam(net.parameters(), lr=0.0025)
        for i in range(warm):
            t = perf_counter()
            batch, info = collect(
                sample(seed, i, n),
                None,
                seed=70000 + seed * 100 + i,
                schedule="track",
                motion="predict",
                imitation=True,
                spatial=spatial,
                engine=engine,
            )
            losses = imitate(net, optimizer, batch, epochs=bc_epochs)
            log.append(
                dict(
                    kind="imitation",
                    update=i + 1,
                    **info,
                    **losses,
                    wall=perf_counter() - t,
                )
            )
            print("imitation", seed, i + 1, losses, flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    if resume:
        opt.load_state_dict(saved["opt"])

    def checkpoint(i):
        pack = dict(
            model=net.state_dict(),
            schema="dynamic43",
            spatial=spatial,
            config=config,
            update=i,
        )
        if i == 0:
            atomic(pack, root / "warm.pt")
        atomic(pack, root / "policy.pt")
        atomic(
            dict(**pack, log=log, rng=torch.get_rng_state(), opt=opt.state_dict()),
            state,
        )
        write_csv(root / "train.csv", log)

    if not resume:
        if validate_every and warm:
            log[-1].update(validate(net, engine, schedule, motion))
            print("initial validation", log[-1]["validation"], flush=True)
        checkpoint(0)
    for i in range(start, updates):
        t = perf_counter()
        batch, info = collect(
            sample(seed, i + 1000, n),
            net,
            seed=4300000 + seed * 10000 + i,
            schedule=schedule,
            motion=motion,
            spatial=spatial,
            engine=engine,
        )
        collect_s = perf_counter() - t
        loss = ppo(
            net,
            opt,
            batch,
            aux=max(0.0, 1 - i / 32) * 0.6,
            learn_schedule=schedule == "learned",
            learn_motion=motion == "learned",
        )
        row = dict(
            kind="ppo",
            update=i + 1,
            **info,
            **loss,
            collect_s=collect_s,
            wall=perf_counter() - t,
        )
        if validate_every and (i + 1) % validate_every == 0:
            row.update(validate(net, engine, schedule, motion))
        log.append(row)
        checkpoint(i + 1)
        if i == 0 or (i + 1) % 8 == 0:
            print(
                "ppo",
                seed,
                i + 1,
                info["success"],
                round(info["busy"], 3),
                round(row["wall"], 2),
                row.get("validation"),
                flush=True,
            )
    return net


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n", type=int, default=96)
    p.add_argument("--updates", type=int, default=80)
    p.add_argument("--schedule", default="learned")
    p.add_argument("--motion", choices=["learned", "predict"], default="learned")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-spatial", action="store_false", dest="spatial")
    p.add_argument("--engine", choices=["native", "python", "auto"], default="auto")
    p.add_argument("--warm", type=int, default=5)
    p.add_argument("--bc-epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=0.00028)
    p.add_argument("--validate-every", type=int, default=16)
    run(**vars(p.parse_args()))
