"""Irregular capture-time histories. No use of motion family, simulator clock or labels online."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ..decision.frontend import Mean, decode
from ..window.score import write
from ..dynamic.train import atomic
from .spec import ROOT, cohort, sha
from .samples import read, file

KINDS = ("last", "flat", "gru")
H = 13
NSEEDS = 3


def tokens(x):
    # The two axes can receive observations at different times. Slot i means rank i
    # within each axis, not necessarily the same image; ages are measured separately.
    a = x[:, :32].reshape(-1, 2, 4, 4)
    center, age, quality, seen = a.unbind(-1)
    dt = (age[:, :, 1:] - age[:, :, :-1]) * seen[:, :, 1:]
    vel = (center[:, :, :-1] - center[:, :, 1:]) * seen[:, :, 1:] / dt.clamp_min(0.05)
    # Right-align the difference with the newer measurement. Oldest has no predecessor.
    z = torch.stack(
        (center, age, quality, seen, F.pad(dt, (0, 1)), F.pad(vel.clip(-3, 3), (0, 1))),
        -1,
    )
    return z.transpose(1, 2).reshape(len(x), 4, 12).flip(1)


class Sequence(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind = kind
        if kind == "gru":
            self.rnn = nn.GRU(12, 32, batch_first=True)
            self.body = nn.Sequential(
                nn.Linear(46, 64), nn.SiLU(), nn.Linear(64, 4 * H)
            )
        else:
            self.body = nn.Sequential(
                nn.Linear(50, 64),
                nn.SiLU(),
                nn.Linear(64, 64),
                nn.SiLU(),
                nn.Linear(64, 4 * H),
            )

    def forward(self, x):
        z = tokens(x)
        side = x[:, 40:42]
        if self.kind == "gru":
            _, h = self.rnn(z)
            inputs = torch.cat((h[0], z[:, -1], side), -1)
        else:
            if self.kind == "last":
                # Remove finite differences, not just the older positions.
                z = z.clone()
                z[:, :3] = 0
                z[:, -1, [4, 5, 10, 11]] = 0
            inputs = torch.cat((z.flatten(1), side), -1)
        y = self.body(inputs).reshape(-1, H, 2, 2)
        base = x[:, [0, 16]][:, None, :]
        return base + y[..., 0], 0.04 + F.softplus(y[..., 1])


def path(kind, s=0):
    return ROOT / "models" / f"track_{kind}_{s}.pt"


def fit(job):
    kind, s = job
    torch.set_num_threads(1)
    torch.manual_seed(492100 + s)
    a = read(file("fit"), cohort("fit"))
    x, y = [torch.from_numpy(a[k]) for k in ("x", "y")]
    m = Sequence(kind)
    opt = torch.optim.AdamW(m.parameters(), lr=0.004, weight_decay=0.006)
    epochs = 26
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, 0.00025)
    start = perf_counter()
    for _ in range(epochs):
        for k in torch.randperm(len(x)).split(768):
            mu, sd = m(x[k])
            err = (mu - y[k]).square()
            loss = (2 * err + 0.35 * (0.5 * err / sd.square() + sd.log())).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        schedule.step()
    atomic(
        dict(state=m.state_dict(), kind=kind, seed=s, source=sha(file("fit"))),
        path(kind, s),
    )
    return dict(
        kind=kind,
        seed=s,
        train=len(x),
        seconds=round(perf_counter() - start, 3),
        nparams=sum(t.numel() for t in m.parameters()),
    )


@lru_cache(maxsize=16)
def load(kind, s=0):
    b = torch.load(path(kind, s), map_location="cpu", weights_only=True)
    if b["kind"] != kind or b["seed"] != s or b["source"] != sha(file("fit")):
        raise ValueError("stale sequence weights")
    m = Sequence(kind)
    m.load_state_dict(b["state"])
    return m.eval()


@torch.inference_mode()
def predict(x, kind, s=0):
    if kind == "old":
        return decode(x)
    if x.ndim != 2 or x.shape[1] != 42 or not len(x) or not np.isfinite(x).all():
        raise ValueError("invalid tracks")
    t = torch.from_numpy(x)
    out = []
    for part in t.split(128):
        z = F.pad(part, (0, 0, 0, 128 - len(part)))
        mu, sd = load(kind, s)(z)
        out.append((mu[: len(part)].clamp(-1.2, 1.2).numpy(), sd[: len(part)].numpy()))
    return tuple(map(np.concatenate, zip(*out)))


class Online(Mean):
    def __init__(self, n, kind, s=0):
        super().__init__(n)
        self.kind, self.seed = kind, s

    def update(self, o):
        k = self.track.observe(o)
        if len(k):
            x = self.track.features(o, k)
            mean, sd = predict(x, self.kind, self.seed)
            self.bank[k, :, :, 0] = mean
            self.bank[k, :, :, 1] = sd


def score(a, kind, s=0):
    m, sd = predict(a["x"], kind, s)
    y = a["y"]
    return dict(
        mse=((m - y) ** 2).mean((1, 2)),
        nll=(np.log(sd) + 0.5 * ((m - y) / sd) ** 2 + 0.5 * np.log(2 * np.pi)).mean(
            (1, 2)
        ),
        cover90=(abs(m - y) <= 1.644854 * sd).mean((1, 2)),
        width90=(3.289708 * sd).mean((1, 2)),
        short=((m[:, :5] - y[:, :5]) ** 2).mean((1, 2)),
        long=((m[:, 5:] - y[:, 5:]) ** 2).mean((1, 2)),
    )


def dev():
    a = read(file("dev"), cohort("dev"))
    rows = []
    for kind in ("old", *KINDS):
        for s in range(1 if kind == "old" else NSEEDS):
            res = score(a, kind, s)
            rows.append(
                dict(
                    kind=kind,
                    seed=s,
                    n=len(a["x"]),
                    **{k: float(x.mean()) for k, x in res.items()},
                )
            )
    write("forecast_dev.csv", rows, ROOT)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    torch.set_num_threads(1)
    jobs = [(k, s) for s in range(NSEEDS) for k in KINDS]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = []
        for row in pool.map(fit, jobs):
            print(row, flush=True)
            rows.append(row)
    write("forecast_train.csv", rows, ROOT)
    dev()
