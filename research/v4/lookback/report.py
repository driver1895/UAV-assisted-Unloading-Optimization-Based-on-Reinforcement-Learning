"""Whole-layout inference. No resampling of the nine correlated actions."""

import numpy as np

from ..twostep.metrics import aggregate, interval, NAMES, DRAWS
from .diagnose import labels, cost_score
from .evaluate import brier, decisions
from .policy import VIEWS
from .records import FIELDS

ARMS = ("geometry", "j", *VIEWS)
PAIRS = (
    ("history", "geometry"),
    ("history", "summary"),
    ("summary", "geometry"),
    ("history", "j"),
    ("j", "geometry"),
)


def predictive(n, win, g, probs, history, draws=DRAWS):
    """Average action loss within each episode, then bootstrap whole layouts."""
    previous_gate = history[:, :, FIELDS.index("gate")] == 2
    valid = history[:, :, [FIELDS.index("fresh_y"), FIELDS.index("fresh_z")]].any(2)
    earlier = (previous_gate & valid).any(1)
    _, opportunity, _ = labels(win, g)
    masks = [
        np.ones(len(win), bool),
        earlier,
        ~earlier,
        opportunity,
        opportunity,
    ]
    taking = np.column_stack(masks).astype(float)
    names = ("brier", "brier_earlier_gate2", "brier_no_earlier_gate2", "top1", "top3")
    values = {}
    for arm in VIEWS:
        p = probs[arm]
        loss = brier(win, g, p)
        score = cost_score(p, g, 1.0)
        best = np.argsort(-score, axis=1, kind="stable")[:, :3]
        successes = np.take_along_axis(win, best, axis=1)
        values[arm] = np.column_stack(
            (
                loss,
                loss,
                loss,
                successes[:, 0],
                successes.any(1),
            )
        )
    difference = (values["history"] - values["summary"]) * taking
    if np.any(taking.sum(0) == 0):
        raise ValueError("empty analysis stratum")
    rng = np.random.default_rng(49840)
    # All non-triggering layouts can share one bin: they contribute zero
    # to both the numerator and the denominator of every conditional mean.
    mass = np.r_[np.ones(len(win)), n - len(win)] / n
    samples = []
    combined = np.column_stack((difference, taking))
    for start in range(0, draws, 128):
        w = rng.multinomial(n, mass, size=min(draws - start, 128))[:, :-1]
        numerator, denominator = np.split(w.astype(float) @ combined, 2, axis=1)
        if (denominator == 0).any():
            raise ValueError("empty resampled stratum")
        samples.append(numerator / denominator)
    lo, hi = np.quantile(np.concatenate(samples), [0.025, 0.975], axis=0)
    result = []
    for col, name in enumerate(names):
        subset = masks[col]
        avg = {arm: values[arm][subset, col].mean() for arm in VIEWS}
        result.append(
            dict(
                metric=name,
                n=int(subset.sum()),
                **avg,
                difference=avg["history"] - avg["summary"],
                lo=lo[col],
                hi=hi[col],
                primary=(col == 0),
            )
        )
    return result


def report(groups, roots, lock):
    n = len(groups["geometry"]["status"])
    idx = roots["row"]
    win = roots["status"] == 1
    g = groups["geometry"]["choice"][idx, 0]
    probs = {arm: roots[arm + "_p"] for arm in ARMS[1:]}
    selection = lock["selection"]
    estimates = predictive(n, win, g, probs, roots["history"])
    metrics, _ = aggregate({name: [groups[name]] for name in ARMS})
    summary, comparison, ranks = [], [], []
    for arm in ARMS:
        choices = groups[arm]["choice"]
        changed = int((choices[idx, 0] != g).sum())
        summary.append(
            dict(
                arm=arm,
                n=n,
                triggered=len(idx),
                changed=changed,
                last_appointments=int((choices[:, 1] >= 0).sum()),
                usable_updates=int((choices[:, 2] >= 0).sum()),
                **dict(zip(NAMES, metrics[arm][0], strict=True)),
            )
        )
        if arm == "geometry":
            continue
        threshold = lock["j_threshold"] if arm == "j" else selection["threshold"]
        penalty = 2 if arm == "j" else 1
        row = decisions(win, g, probs[arm], threshold, penalty)
        if row["changed"] != changed:
            raise ValueError("online and diagnostic choices disagree")
        ranks.append(dict(arm=arm, penalty=penalty, threshold=threshold, **row))
    for arm, ref in PAIRS:
        a = groups[arm]["status"] == 1
        b = groups[ref]["status"] == 1
        gain, loss = int((a & ~b).sum()), int((~a & b).sum())
        delta = interval(metrics[arm] - metrics[ref])
        np.testing.assert_allclose(delta["success"] * n, gain - loss, atol=1e-9, rtol=0)
        if ref == "geometry":
            r = next(row for row in ranks if row["arm"] == arm)
            if (gain, loss) != (r["rescued"], r["lost"]):
                raise ValueError("rank accounting mismatch")
        comparison.append(dict(arm=arm, ref=ref, rescued=gain, lost=loss, **delta))
    first, matched = comparison[:2]
    decision = dict(
        development_pass=selection["dev_pass"],
        predictive_improvement=bool(estimates[0]["hi"] < 0),
        deployment_accepted=bool(
            selection["dev_pass"]
            and first["gate"]
            and first["collision_hi"] <= 0
            and matched["success_lo"] > 0
        ),
    )
    return dict(
        summary=summary, pairs=comparison, ranking=ranks, predictive=estimates
    ), decision
