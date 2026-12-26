"""Scores on frozen paired labels. Outcome data never enters the decision head."""

import numpy as np

from ..twostep.metrics import aggregate, NAMES
from .diagnose import labels, cost_score, ranking
from .policy import pick


def brier(win, geometry, probs):
    base, _, other = labels(win, geometry)
    truth = np.stack((~base[:, None] & win, base[:, None] & ~win), axis=2)
    error = probs.astype(float) - truth
    # The probability error on the third class is minus the sum of the first two.
    squared = (error**2).sum(2) + error.sum(2) ** 2
    return squared[other].reshape(len(win), -1).mean(1)


def decisions(win, g, probs, threshold, penalty=1):
    base, opp, _ = labels(win, g)
    score = cost_score(probs, g, penalty)
    rows = np.arange(len(g))
    best = score.argmax(1)
    success = win[rows, best]
    allowed = score.max(1) > threshold
    correct = opp & success
    return dict(
        brier=float(brier(win, g, probs).mean()),
        **ranking(win, g, score),
        ranking_miss=int((opp & ~success).sum()),
        threshold_miss=int((correct & ~allowed).sum()),
        permitted_opportunities=int((opp & allowed).sum()),
        changed=int(allowed.sum()),
        rescued=int((correct & allowed).sum()),
        lost=int((base & allowed & ~success).sum()),
    )


def mission(base, branches, row, choice):
    out = {k: v.copy() for k, v in base.items()}
    for k in out:
        out[k][row] = branches[k][np.arange(len(row)), choice]
    return out


def screen(base, branches, row, g, probs, margins):
    groups = {"geometry": [mission(base, branches, row, g)]}
    for margin in margins:
        chosen = pick(probs, g, margin)
        groups[margin] = [mission(base, branches, row, chosen)]
    outcomes, _ = aggregate(groups, draws=0)
    table = []
    for margin in margins:
        numeric = outcomes[margin][0]
        delta = dict(zip(NAMES, numeric - outcomes["geometry"][0], strict=True))
        counts = decisions(branches["status"] == 1, g, probs, margin)
        eligible = (
            (counts["rescued"] - counts["lost"]) / len(base["status"]) >= 0.002
            and delta["risk"] <= 0
            and delta["collision"] <= 0
            and abs(delta["shots"]) <= 0.10
            and abs(delta["busy_s"]) <= 0.020
        )
        table.append(
            dict(
                threshold=margin,
                **counts,
                qualifies=bool(eligible),
                **dict(zip(NAMES, numeric, strict=True)),
                **{f"delta_{key}": v for key, v in delta.items()},
            )
        )
    return table
