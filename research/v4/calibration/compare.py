"""Matched intervention budgets, common states, and scoring of the same nomination."""

import numpy as np

from .policy import METHODS, VIEWS, truth

RATES = (0.05, 0.10, 0.20, 0.35)
PRIMARY = 0.20
BINS = (0, 0.01, 0.025, 0.05, 0.10, 0.20, 0.40, 1.0)


def errors(p, y):
    p, y = p.astype(float), y.astype(float)
    delta = p - y
    brier = (delta**2).sum(1) + delta.sum(1) ** 2
    probability = (p * y).sum(1) + (1 - y.sum(1)) * (1 - p.sum(1))
    return brier, -np.log(probability.clip(1e-12, 1.0))


def count(events, mask):
    gain, loss = events[mask].sum(0).astype(int)
    return dict(
        changed=int(mask.sum()), rescued=int(gain), lost=int(loss), net=int(gain - loss)
    )


def outcomes(win, g, choices):
    y = truth(win, g)
    return {k: y[np.arange(len(g)), c.action] for k, c in choices.items()}


def order(score):
    if score.ndim != 1 or not np.isfinite(score).all():
        raise ValueError("finite scores required")
    return np.argsort(-score, kind="stable")


def quota(score, rate):
    if not 0 <= rate <= 1:
        raise ValueError("invalid intervention rate")
    used = np.zeros(len(score), bool)
    used[order(score)[: round(len(score) * rate)]] = True
    return used


def budgets(split, win, g, choices):
    effects = outcomes(win, g, choices)
    rows = []
    for rate in RATES:
        common = quota(choices["history"].score, rate)
        for method in METHODS:
            prop = choices[method]
            own = quota(prop.score, rate)
            for mask_name, mask in (("own", own), ("history", common)):
                rows.append(
                    dict(
                        split=split,
                        mask=mask_name,
                        method=method,
                        rate=rate,
                        triggers=len(g),
                        **count(effects[method], mask),
                        same_as_history=int(
                            (mask & (prop.action == choices["history"].action)).sum()
                        ),
                        overlap_with_history=int((mask & common).sum()),
                    )
                )
    return rows


def reliability(split, win, g, choices, old):
    rows, bins = [], []
    effects = outcomes(win, g, choices)
    for view in VIEWS:
        original = choices[view]
        calibrated = choices["cal_" + view]
        np.testing.assert_array_equal(calibrated.action, original.action)
        y = effects[view]
        masks = {
            "nominated": np.ones(len(g), bool),
            "executed": original.score > 0,
            "earlier": (original.score > 0) & old,
            "no_earlier": (original.score > 0) & ~old,
        }
        for subset, mask in masks.items():
            if not mask.any():
                raise ValueError("no calibration observations")
            for model, proposal in (("raw", original), ("cal", calibrated)):
                p = proposal.p[mask].astype(float)
                target = y[mask]
                brier, nll = errors(p, target)
                record = dict(split=split, view=view, subset=subset, model=model)
                row = dict(
                    **record,
                    **count(y, mask),
                    predicted_rescue=p[:, 0].sum(),
                    predicted_loss=p[:, 1].sum(),
                    predicted_net=p[:, 0].sum() - p[:, 1].sum(),
                    brier=brier.mean(),
                    log_loss=nll.mean(),
                )
                for j, event in enumerate(("rescue", "loss")):
                    groups = np.searchsorted(BINS[1:-1], p[:, j], side="right")
                    gap = p[:, j] - target[:, j]
                    row[event + "_bias"] = gap.mean()
                    absolute = 0.0
                    for i in np.unique(groups):
                        active = groups == i
                        absolute += abs(gap[active].sum())
                        bins.append(
                            dict(
                                **record,
                                event=event,
                                lo=BINS[i],
                                hi=BINS[i + 1],
                                n=int(active.sum()),
                                predicted=p[active, j].mean(),
                                observed=target[active, j].mean(),
                            )
                        )
                    row[event + "_ece"] = absolute / len(target)
                rows.append(row)
    return rows, bins
