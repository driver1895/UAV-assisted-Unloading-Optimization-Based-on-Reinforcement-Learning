"""Post hoc check using whole balanced blocks, including stronger reference policies."""

import numpy as np
import torch

from ..twostep.world import BLOCK
from ..window.score import write
from .demo import verified_data, table
from .freeze import ROOT

DRAWS = 10000
NAMES = ("history", "summary", "cal_history", "joint")


def integrate(ordered, block_counts, block_ids, quota):
    # Independent of report.selected_counts. Compute the full cumulative
    # empirical distribution and truncate it at each resampled quota.
    mass = block_counts[:, block_ids[ordered]]
    cumulative = np.cumsum(mass, axis=1, dtype=np.int32)
    np.minimum(cumulative, quota[:, None], out=cumulative)
    used = np.diff(cumulative, axis=1, prepend=np.zeros_like(cumulative[:, :1]))
    np.testing.assert_array_equal(used.sum(1), quota)
    return used.astype(float)


def check(raw, calibrated, outcome):
    # Full three-class probabilities and one-hot labels.
    actual = np.column_stack([outcome, 1 - outcome.sum(1)])

    def score(prob):
        p = np.column_stack([prob, 1 - prob.sum(1)])
        return np.sum((p - actual) ** 2, axis=1)

    return score(calibrated.astype(float)) - score(raw.astype(float))


def interval(key, values):
    lo, hi = np.quantile(values[1:], [0.025, 0.975])
    return dict(metric=key, estimate=values[0], lo=lo, hi=hi)


def main():
    torch.set_num_threads(1)
    _, _, s, roots, groups, choices = verified_data()
    n = len(s["keys"])
    blocks = n // BLOCK
    idx = roots["row"]
    ids = idx // BLOCK
    success = {name: x["status"] == 1 for name, x in groups.items()}
    g = success["geometry"][idx]
    y = roots["status"] == 1
    effects, ranks = {}, {}
    for name in NAMES:
        w = y[np.arange(len(idx)), choices[name].action]
        effects[name] = np.column_stack((~g & w, g & ~w)).astype(float)
        ranks[name] = np.lexsort((idx, -choices[name].score))
    active = choices["history"].score > 0
    difference = check(
        choices["history"].p, choices["cal_history"].p, effects["history"]
    )
    per_block = np.column_stack(
        [
            np.bincount(ids, weights=active, minlength=blocks),
            np.bincount(ids, weights=active * difference, minlength=blocks),
            np.bincount(ids, minlength=blocks),
            *(
                success[name].reshape(blocks, BLOCK).sum(1)
                for name in ("joint", "geometry", "history", "summary")
            ),
        ]
    )
    rng = np.random.default_rng(49972)
    simulated = {}
    for start in range(0, DRAWS + 1, 64):
        weights = rng.multinomial(
            blocks, np.full(blocks, 1 / blocks), min(64, DRAWS + 1 - start)
        ).astype(np.int32)
        if start == 0:
            weights[0] = 1
        tally = weights @ per_block
        draws = {"history_brier": tally[:, 1] / tally[:, 0]}
        k = np.rint(0.20 * tally[:, 2]).astype(np.int32)
        own = {}
        for name in NAMES:
            order = ranks[name]
            used = integrate(order, weights, ids, k)
            own[name] = used @ effects[name][order] / k[:, None]
            if name == "history":
                fixed = {
                    m: used @ effects[m][order] / k[:, None]
                    for m in ("joint", "history", "summary")
                }
        for i, ref in enumerate(("geometry", "history", "summary")):
            draws["online_joint_vs_" + ref] = (tally[:, 3] - tally[:, 4 + i]) / n
        for mask, counts in (("own", own), ("fixed", fixed)):
            for ref in ("geometry", *counts):
                if ref == "joint":
                    continue
                d = counts["joint"] - (0 if ref == "geometry" else counts[ref])
                key = mask + "_joint_vs_" + ref
                draws[key + "_loss"] = d[:, 1]
                draws[key + "_net"] = d[:, 0] - d[:, 1]
        for name, v in draws.items():
            simulated.setdefault(name, []).append(v)
    rows = [interval(name, np.concatenate(v)) for name, v in simulated.items()]
    points = {r["metric"]: r["estimate"] for r in rows}
    for r in table("matched_ci"):
        if r["method"] != "joint":
            continue
        key = ("fixed" if r["mask"] == "history" else "own") + "_joint_vs_" + r["ref"]
        for term in ("loss", "net"):
            np.testing.assert_allclose(
                points[key + "_" + term], float(r[term + "_rate"]), atol=1e-12
            )
    reference = next(
        r
        for r in table("calibrated_ci")
        if r["view"] == "history" and r["subset"] == "executed"
    )
    np.testing.assert_allclose(
        points["history_brier"], float(reference["brier_diff"]), atol=1e-12
    )
    write("block_sensitivity.csv", rows, ROOT)
    print("paired block check", len(rows), "effects", DRAWS, "resamples")


if __name__ == "__main__":
    main()
