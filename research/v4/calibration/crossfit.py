"""Fit fresh 4.9K predictors on complete layouts, with a nested outer holdout."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ..approach.spec import save
from ..lookback.collect import ROOT as K
from ..lookback.develop import development, fit
from ..lookback.freeze import verify_lock as verify_k
from ..lookback.policy import VIEWS, features, load, predict
from ..twostep.physics import A
from ..twostep.policy import rule
from ..twostep.world import LAB, BLOCK, SEEDS, design, sha
from ..window.score import write

ROOT = LAB / "research/results49l"
HERE = Path(__file__).resolve().parent
LOCAL = LAB / "runs/49l"
FOLDS = 5
SEED = 49901
HEAD = "factor"


def partition(n):
    # Shuffle balanced 160-layout simulation blocks, before selecting triggers.
    if n <= 0 or n % (FOLDS * BLOCK):
        raise ValueError("whole balanced folds required")
    rng = np.random.default_rng(SEED)
    return np.repeat(rng.permutation(n // BLOCK) % FOLDS, BLOCK)


def omissions():
    return [(i,) for i in range(FOLDS)] + list(combinations(range(FOLDS), 2))


def source():
    return "-".join(sha(p)[:16] for p in (K / "lock.json", HERE / "crossfit.py"))


def worker(inputs):
    omitted, fold, x, h, win, g = inputs
    torch.set_num_threads(1)
    test = np.isin(fold, omitted)
    train = ~test
    if not train.any() or not test.any():
        raise ValueError("empty fold")
    ps = []
    # Fit and standardize strictly inside this training complement. No
    # previous full-data parameters are used for out-of-fold predictions.
    with TemporaryDirectory(dir=LOCAL) as folder:
        output = Path(folder)
        (output / "models").mkdir()
        for view in VIEWS:
            z = features(x[train], h[train], view)
            fit(z, win[train], g[train], HEAD, view, output)
            models = load(output, HEAD, view)
            ps.append(predict(models, x[test], h[test], view))
    return omitted, test, np.stack(ps, axis=1)


def checked(output):
    with np.load(output / "oof.npz", allow_pickle=False) as d:
        data = dict(d)
    if data["source"].item() != source():
        raise ValueError("cross-fit inputs changed")
    s = design("train")
    row = data["row"]
    fold = data["fold"]
    np.testing.assert_array_equal(data["layout_fold"], partition(len(s["keys"])))
    np.testing.assert_array_equal(data["keys"], s["keys"][row])
    np.testing.assert_array_equal(fold, data["layout_fold"][row])
    if len(np.unique(row)) != len(row) or np.any(np.diff(row) <= 0):
        raise ValueError("duplicate or reordered triggers")
    shape = (len(row), len(VIEWS), A, 2)
    if data["outer"].shape != shape or data["inner"].shape != (FOLDS, *shape):
        raise ValueError("bad fold dimensions")
    for i, p in enumerate([data["outer"], *data["inner"]]):
        used = fold != i - 1
        if (
            not np.isfinite(p).all()
            or (p[used] <= 0).any()
            or (p[used].sum(-1) > 1.000001).any()
            or p[~used].any()
        ):
            raise ValueError("missing or out-of-fold contamination")
    return data


def main(output, workers):
    torch.set_num_threads(1)
    lock = verify_k(K)
    if lock["selection"]["head"] != HEAD:
        raise ValueError("expected frozen factorized head")
    if (output / "oof.npz").exists():
        print("checked", len(checked(output)["row"]), "out-of-fold triggers")
        return
    if (output / "lock.json").exists():
        raise ValueError("missing frozen evidence")
    LOCAL.mkdir(exist_ok=True, parents=True)
    output.mkdir(parents=True, exist_ok=True)
    base, b, row, x, h = development("train", lock["cfg"])
    g = rule(x, 0, lock["cfg"])
    layout_fold = partition(len(base["status"]))
    fold = layout_fold[row]
    win = b["status"] == 1
    keys = design("train")["keys"]
    shape = (len(row), len(VIEWS), A, 2)
    outer = np.zeros(shape, "f")
    inner = np.zeros((FOLDS, *shape), "f")
    audit = []
    jobs = [(o, fold, x, h, win, g) for o in omissions()]
    with ProcessPoolExecutor(workers) as pool:
        for omitted, test, p in pool.map(worker, jobs):
            held = np.isin(layout_fold, omitted)
            np.testing.assert_array_equal(held[row], test)
            if len(omitted) == 1:
                outer[test] = p
            else:
                for i in omitted:
                    # For validating fold i, each other fold j gets predictions
                    # from the complement of {i,j}. Never re-use outer[j].
                    use = fold[test] != i
                    inner[i, test & (fold != i)] = p[use]
            audit.append(
                dict(
                    held_out="_".join(map(str, omitted)),
                    train_layouts=int((~held).sum()),
                    held_layouts=int(held.sum()),
                    train_triggers=int((~test).sum()),
                    predicted_triggers=int(test.sum()),
                    fits=len(SEEDS) * len(VIEWS),
                    overlap=len(np.intersect1d(keys[held], keys[~held])),
                )
            )
            print("fitted", omitted, "held triggers", test.sum(), flush=True)
    write("folds.csv", audit, output)
    save(
        output / "oof.npz",
        source=source(),
        keys=keys[row],
        layout_fold=layout_fold,
        row=row,
        fold=fold,
        outer=outer,
        inner=inner,
    )
    checked(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    main(args.output, args.workers)
