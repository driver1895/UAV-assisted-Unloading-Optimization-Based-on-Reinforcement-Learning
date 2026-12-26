"""A shared scorer of six proposals. It can be called before issuing the reservation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from time import perf_counter
import numpy as np
import torch
from torch import nn
from ...dynamic.train import atomic
from ...approach.spec import save
from ...window.score import write
from ..spec import WAIT, SEEDS
from ..learn import utility
from ..control import PRE, authority
from ..fields import load
from ..collect import file
from .world import LOCAL, OUT, sha, simulate

KINDS = ("shared", "no_clock")


def proposals(x, lag, kind):
    if kind not in KINDS or x.ndim != 2 or x.shape[1] != len(PRE):
        raise ValueError("bad proposal input")

    def get(key):
        return x[:, PRE.index(key), None].astype(float)

    wait = np.broadcast_to(WAIT, (len(x), 6))
    gap = get("front_time") - get("service_estimate") - lag / 1000.0 - wait
    distance = get("dist") - get("vx").clip(1.5, 3) * wait
    # This ablation retains expected image geometry while omitting the configured
    # delay and the derived time-to-act. Distance and velocity remain indirect cues.
    timing = np.concatenate((gap[..., None], authority(gap)), axis=2)
    if kind == "no_clock":
        timing.fill(0)
    shared = np.concatenate((wait[..., None], distance[..., None], timing), 2)
    names = (
        "dist",
        "delay",
        "vx",
        "vy",
        "vz",
        "capture_age",
        "count_y",
        "count_z",
        "age_y",
        "age_z",
        "quality_y",
        "quality_z",
        "mean_y",
        "mean_z",
        "scale_y",
        "scale_z",
        "velocity_y",
        "velocity_z",
        "y",
        "z",
        "delta_y",
        "delta_z",
        "tilt_x",
        "tilt_y",
    )
    context = np.stack([get(k)[:, 0] for k in names], 1)
    return np.concatenate(
        (shared, np.broadcast_to(context[:, None, :], (len(x), 6, len(names)))), axis=2
    ).astype("f")


class Scorer(nn.Module):
    def __init__(self, dim=29):
        super().__init__()
        self.register_buffer("mu", torch.zeros(dim))
        self.register_buffer("sd", torch.ones(dim))
        self.model = nn.Sequential(
            nn.Linear(dim, 48),
            nn.SiLU(),
            nn.Linear(48, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(self, t):
        return self.model(((t - self.mu) / self.sd).clip(-5, 5)).squeeze(-1)


def target(a, out):
    used = utility(out["status"], out["speed"], out["ticks"], a["work"])
    ignore = utility(
        a["status"][:, :, 0], a["speed"][:, :, 0], a["ticks"][:, :, 0], a["work"]
    )
    return used - ignore


def training_data():
    _, a, sim = load("train")
    delayed = simulate(a, sim.path, 400)
    y = np.stack([target(a, out) for out in (simulate(a, sim.path, 0), delayed)], 0)
    save(LOCAL / "fit.npz", x=a["x1"], labels=y, source=sha(file("train")))
    print("training data", len(a["row"]), flush=True)


def path(kind, s):
    return OUT / "models" / f"{kind}_{s}.pt"


def worker(job):
    kind, s = job
    torch.set_num_threads(1)
    torch.manual_seed(49400 + s)
    with np.load(LOCAL / "fit.npz", allow_pickle=False) as d:
        x = torch.from_numpy(
            np.concatenate([proposals(d["x"], lag, kind) for lag in (0, 400)])
        )
        y = torch.from_numpy(d["labels"].reshape(-1, 6))
        if d["source"].item() != sha(file("train")):
            raise ValueError("stale training rows")
    m = Scorer()
    m.mu.copy_(x.mean((0, 1)))
    m.sd.copy_(x.std((0, 1)).clamp_min(0.05))
    opt = torch.optim.AdamW(m.parameters(), lr=0.003, weight_decay=0.008)
    t = perf_counter()
    for epoch in range(18):
        if epoch == 13:
            opt.param_groups[0]["lr"] *= 0.3
        for i in torch.randperm(len(x)).split(512):
            diff = m(x[i]) - y[i]
            loss = (
                diff - diff.mean(1, keepdim=True)
            ).square().mean() + 0.15 * diff.mean(1).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
            opt.step()
    atomic(dict(kind=kind, seed=s, state=m.state_dict()), path(kind, s))
    return dict(
        arm=kind,
        seed=s,
        seconds=perf_counter() - t,
        epochs=18,
        layouts=len(x) // 2,
        rows=len(x),
    )


@lru_cache(maxsize=16)
def parameters(kind, s):
    d = torch.load(path(kind, s), map_location="cpu", weights_only=True)
    if d["kind"] != kind or d["seed"] != s:
        raise ValueError("incorrect scorer")
    return {k: v.numpy().astype(float) for k, v in d["state"].items()}


def choose(x, ms, kind, s):
    z = proposals(x, ms, kind)
    d = parameters(kind, s)
    t = ((z - d["mu"]) / d["sd"]).clip(-5, 5)
    for k in (0, 2, 4):
        t = (
            np.einsum("...i,ji->...j", t, d[f"model.{k}.weight"], optimize=False)
            + d[f"model.{k}.bias"]
        )
        if k < 4:
            t = t / (1 + np.exp(-t))
    if not np.isfinite(t).all():
        raise ValueError("invalid policy output")
    return t[:, :, 0].argmax(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if (OUT / "lock.json").exists():
        raise FileExistsError("supplement frozen")
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    training_data()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(worker, [(kind, s) for kind in KINDS for s in SEEDS]))
    write("train.csv", rows, OUT)
    print(len(rows), "models")
