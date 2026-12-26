"""Re-sample hidden innovations after the decision, holding public history fixed."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import torch

from ..approach.spec import save
from ..decision.options import fixed
from ..dynamic.scene import START
from ..twostep.data import read
from ..twostep.policy import rule
from ..twostep.world import BLOCK, design, part
from ..uplift.develop import ROOT as J, geometric_continuations, verify
from ..window.score import write
from ..window.world import STEPS, EXTENT, impulse
from .branches import prefix, follow
from .collect import ROOT, read_history

NOISE_DRAWS = 8
MOTION_DRAWS = 16


def continuations(seed, tick):
    # Match random_acceleration exactly until the decision. Replace only white
    # innovations that cannot affect the causal convolution on or before tick.
    kernel = impulse()
    count = STEPS + len(kernel) - 1
    raw = np.random.default_rng([4901, int(seed)]).normal(size=(count, 2, 2))
    noise = np.broadcast_to(raw[:, 1], (MOTION_DRAWS, count, 2)).copy()
    cut = int(tick) + len(kernel)
    rng = np.random.default_rng([49811, int(seed)])
    noise[1:, cut:] = rng.normal(size=noise[1:, cut:].shape)
    size = count + len(kernel) - 1
    spectrum = np.fft.rfft(noise, n=size, axis=1)
    spectrum *= np.fft.rfft(kernel, n=size)[None, :, None]
    z = np.fft.irfft(spectrum, n=size, axis=1)[:, len(kernel) - 1 : count]
    return START[1:] + EXTENT * np.tanh(0.75 * z)


def block(job):
    i, cfg = job
    torch.set_num_threads(1)
    s = part(design("valid"), slice(i, i + BLOCK))
    _, roots, snap = prefix(s)
    ids = roots["row"]
    n = len(ids)
    noisy = snap.take(np.repeat(np.arange(n), NOISE_DRAWS), fixed())
    noisy.e.cases = [
        replace(c, seed=c.seed + (j % NOISE_DRAWS) * 100000000)
        for j, c in enumerate(noisy.e.cases)
    ]
    noise = follow(noisy, cfg)["status"].reshape(n, NOISE_DRAWS, -1)
    k = np.flatnonzero(s["panels"][ids] == "accel")
    motion = snap.take(np.repeat(k, MOTION_DRAWS), fixed())
    for j, lane in enumerate(k):
        t = snap.e.ticks[lane]
        sample = continuations(s["keys"][ids[lane]], t)
        original = snap.e.path[lane, :, 1]
        np.testing.assert_allclose(sample[0], original, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            sample[:, : t + 1],
            np.broadcast_to(original[: t + 1], sample[:, : t + 1].shape),
            atol=1e-12,
            rtol=0,
        )
        # Keep the exact original floating point prefix and reference path.
        sub = slice(j * MOTION_DRAWS + 1, (j + 1) * MOTION_DRAWS)
        motion.e.path[sub, t + 1 :, 1] = sample[1:, t + 1 :]
    drift = follow(motion, cfg)["status"].reshape(len(k), MOTION_DRAWS, -1)
    return dict(
        row=ids + i,
        t1=roots["t1"],
        x1=roots["x1"],
        history=roots["history"],
        noise=noise.astype("i1"),
        motion_row=ids[k] + i,
        motion=drift.astype("i1"),
    )


def describe(kind, status, geometry):
    win = status == 1
    possible = win.any(2)
    geom = win[np.arange(len(win)), :, geometry]
    fixed_value = win.mean(1).max(1)
    informed = possible.mean(1)
    rescue = ~geom[:, :, None] & win
    harm = geom[:, :, None] & ~win
    return dict(
        source=kind,
        prefixes=len(win),
        draws=win.shape[1],
        any_action_flips=int((win.any(1) & ~win.all(1)).any(1).sum()),
        geometry_flips=int((geom.any(1) & ~geom.all(1)).sum()),
        same_action_rescues_and_harms=int((rescue.any(1) & harm.any(1)).any(1).sum()),
        requires_future=int((informed > fixed_value).sum()),
        best_fixed_expected=float(fixed_value.sum()),
        future_informed_expected=float(informed.sum()),
        inaccessible_triggered_pp=float(100 * (informed - fixed_value).mean()),
    )


def main(workers):
    cfg = verify(J)["cfg"]
    s = design("valid")
    _, tree = read("valid")
    jobs = [(i, cfg) for i in range(0, len(s["keys"]), BLOCK)]
    with ProcessPoolExecutor(workers) as pool:
        pieces = list(pool.map(block, jobs))
    results = {k: np.concatenate([v[k] for v in pieces]) for k in pieces[0]}
    for k in ("row", "t1", "x1"):
        np.testing.assert_array_equal(results[k], tree[k])
    np.testing.assert_array_equal(results["history"], read_history("valid")["history"])
    original = geometric_continuations(tree, cfg)["status"]
    g = rule(tree["x1"], 0, cfg)
    report = []
    for kind, rows in (("noise", tree["row"]), ("motion", results["motion_row"])):
        idx = np.searchsorted(tree["row"], rows)
        np.testing.assert_array_equal(tree["row"][idx], rows)
        np.testing.assert_array_equal(results[kind][:, 0], original[idx])
        report.append(describe(kind, results[kind], g[idx]))
    save(
        ROOT / "repeated.npz",
        **{k: results[k] for k in ("row", "noise", "motion_row", "motion")},
    )
    write("repeated.csv", report, ROOT)
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    main(p.parse_args().workers)
