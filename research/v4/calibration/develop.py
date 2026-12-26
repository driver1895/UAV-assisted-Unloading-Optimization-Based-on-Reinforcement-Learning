"""Nested development evaluation and reproducible training of the second layer."""

import argparse
from pathlib import Path

import numpy as np
import torch

from ..conditional.spec import store
from ..lookback.develop import development
from ..lookback.evaluate import mission
from ..twostep.metrics import NAMES, aggregate
from ..twostep.policy import rule
from ..window.score import write
from .crossfit import FOLDS, K, ROOT, checked, verify_k
from .policy import (
    METHODS,
    CANDIDATES,
    Proposal,
    earlier,
    fit,
    models,
    probabilities,
    propose,
)
from .compare import RATES, budgets, count, order, outcomes, reliability


def nested(oof, g, x, h, win):
    result = {}
    folds = oof["fold"]
    train = oof["outer"]
    for j in range(FOLDS):
        test = folds == j
        used = ~test
        p = oof["inner"][j, used]
        fitted = fit(p, g[used], x[used], h[used], win[used])
        pred = propose(fitted, train[test], g[test], x[test], h[test])
        for name, current in pred.items():
            if name not in result:
                result[name] = Proposal(
                    np.full(len(x), -1, int), np.zeros((len(x), 2), current.p.dtype)
                )
            result[name].action[test] = current.action
            result[name].p[test] = current.p
    for proposal in result.values():
        if (proposal.action < 0).any() or (proposal.action == g).any():
            raise ValueError("incomplete out-of-fold nominations")
    return result, fit(train, g, x, h, win)


def compute(output):
    cfg = verify_k(K)["cfg"]
    oof = checked(output)
    data = {}
    for split in ("train", "valid"):
        base, b, row, x, h = development(split, cfg)
        g = rule(x, 0, cfg)
        win = b["status"] == 1
        if split == "train":
            np.testing.assert_array_equal(row, oof["row"])
            choices, fitted = nested(oof, g, x, h, win)
        else:
            p = probabilities(models(), x, h)
            choices = propose(fitted, p, g, x, h)
        data[split] = (base, b, row, g, choices, earlier(h))
    return fitted, data


def grid(oof_choices):
    result = []
    for method in METHODS:
        result.append((method, 0.0))
        if method not in CANDIDATES:
            continue
        score = oof_choices[method].score
        descending = score[order(score)]
        for rate in RATES:
            k = round(rate * len(score))
            threshold = float((descending[k - 1] + descending[k]) / 2)
            if threshold > 0 and (method, threshold) not in result:
                result.append((method, threshold))
    return result


def evaluate(split, base, b, row, g, choices, operating):
    effects = outcomes(b["status"] == 1, g, choices)
    groups = {"geometry": [mission(base, b, row, g)]}
    for method, threshold in operating:
        selected = choices[method].choose(g, threshold)
        groups[(method, threshold)] = [mission(base, b, row, selected)]
    metrics, _ = aggregate(groups, draws=0)
    rows = []
    for method, threshold in operating:
        result = metrics[(method, threshold)][0]
        delta = dict(zip(NAMES, result - metrics["geometry"][0], strict=True))
        changed = choices[method].score > threshold
        stats = count(effects[method], changed)
        np.testing.assert_allclose(
            delta["success"] * len(base["status"]), stats["net"], atol=1e-8
        )
        rows.append(
            dict(
                split=split,
                method=method,
                threshold=threshold,
                layouts=len(base["status"]),
                triggers=len(g),
                **stats,
                **{f"delta_{k}": v for k, v in delta.items()},
            )
        )
    return rows


def main(output):
    torch.set_num_threads(1)
    if (output / "lock.json").exists():
        from .freeze import verify

        print(verify(output)["selection"])
        return
    fitted, data = compute(output)
    store(output / "models.json", fitted)
    operating = grid(data["train"][4])
    tables = {k: [] for k in ("development", "calibration", "reliability", "budgets")}
    for split, (base, b, row, g, choices, old) in data.items():
        win = b["status"] == 1
        tables["development"].extend(
            evaluate(split, base, b, row, g, choices, operating)
        )
        calibration, bins = reliability(split, win, g, choices, old)
        tables["calibration"].extend(calibration)
        tables["reliability"].extend(bins)
        tables["budgets"].extend(budgets(split, win, g, choices))
    for name, rows in tables.items():
        write(name + ".csv", rows, output)
    for r in tables["development"]:
        print(
            r["split"],
            r["method"],
            round(r["threshold"], 5),
            r["changed"],
            r["rescued"],
            r["lost"],
            r["net"],
            round(r["delta_risk"], 6),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT)
    main(parser.parse_args().output)
