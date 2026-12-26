"""Exploratory timing ablation. Development-only and excluded from the confirmation arms."""

import argparse
from pathlib import Path

import numpy as np
import torch

from ..lookback.develop import development
from ..twostep.physics import A
from ..twostep.policy import rule
from ..window.score import write
from .crossfit import ROOT, K, FOLDS, checked, verify_k
from .policy import raw, best, context, logit, truth, models, probabilities
from .timing import estimates
from .compare import RATES, quota, count


def probe(output):
    torch.set_num_threads(1)
    if (output / "lock.json").exists():
        raise ValueError("run development probes in a new directory")
    cfg = verify_k(K)["cfg"]
    data = checked(output)
    rows = []
    for split in ("train", "valid"):
        _, b, row, x, h = development(split, cfg)
        g = rule(x, 0, cfg)
        y = truth(b["status"] == 1, g)
        other = np.arange(A) != g[:, None]
        idx = np.arange(len(x))
        if split == "train":
            np.testing.assert_array_equal(data["row"], row)
            p = data["outer"]
        else:
            p = probabilities(models(), x, h)
        timing = estimates(x, g, cfg)

        def terms(probs, i):
            shared = context(probs, g[i], x[i], h[i], raw(probs, g[i]))
            return {
                "timed": np.concatenate([shared, timing[i]], 2),
                "timing_only": np.concatenate([shared[:, :, 6:], timing[i]], 2),
            }

        def train(designs, i):
            return {
                k: logit.fit(z[other[i]], y[i][other[i]], per_layout=A - 1)
                for k, z in designs.items()
            }

        full = terms(p, idx)
        if split == "train":
            final = train(full, idx)
            result = {k: np.zeros_like(y, dtype=float) for k in full}
            for j in range(FOLDS):
                used = data["fold"] != j
                inner = terms(data["inner"][j, used], used)
                for key, model in train(inner, used).items():
                    result[key][~used] = logit.apply(model, full[key][~used])
        else:
            result = {k: logit.apply(final[k], z) for k, z in full.items()}
        for key, q in result.items():
            pred = best(q, g)
            effects = y[idx, pred.action]
            masks = [("positive", 0.0, pred.score > 0)]
            for rate in RATES:
                masks.append(("own", rate, quota(pred.score, rate)))
                masks.append(("history", rate, quota(raw(p, g)["history"].score, rate)))
            for source, rate, mask in masks:
                rows.append(
                    dict(
                        split=split,
                        method=key,
                        mask=source,
                        rate=rate,
                        **count(effects, mask),
                    )
                )
    write("timing_probe.csv", rows, output)
    print("timing ablations", len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT)
    probe(parser.parse_args().output)
