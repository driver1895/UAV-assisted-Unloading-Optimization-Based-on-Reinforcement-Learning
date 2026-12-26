"""Matched flight outcomes and probability scoring. Never impute a missing decision."""

import csv
import numpy as np
from ..braking.report import Paired
from ..braking.safety import describe, endpoints
from ..intervention.paired import conditional_auc
from .data import valid
from .spec import ROOT


def write(filename, rows, root=ROOT):
    with (root / filename).open("w", encoding="utf8", newline="") as f:
        file = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        file.writeheader()
        file.writerows(rows)


def eligible(a):
    return np.stack(
        [np.ones_like(a["passed"], bool), (a["passed"] >= 1) & a["approach"][..., 1]],
        -1,
    )


def safety(a, relative=True):
    result = describe(a)
    match = a["match"]
    fired = a["tick"] >= 0
    exposed = eligible(a)
    approach = exposed.sum(axis=(0, 1, 2))
    wrong = a["wrong"]
    # At most one command per ordinal. Two ordinals might refer to the same
    # physical gate. Count such pairs explicitly, even if the mission fails.
    assigned = fired[..., :, None] & (
        abs(a["planes"][..., :, None] - a["frame"][..., None, :]) <= 0.40
    )
    result.update(
        any_wrong=wrong.any(-1).mean(),
        wrong=wrong.sum(),
        duplicate=(assigned.sum(axis=-2) > 1).any(-1).sum(),
        not_covered=(exposed & ~match).any(-1).mean(),
        unmatched_fires=(fired & ~assigned.any(-1)).sum(),
        both_missed=(~fired.any(-1)).sum(),
        unresolved=(match & (a["target"] < 0)).sum(),
    )
    for i in range(2):
        prefix = "g" + str(i + 1) + "_"
        use = exposed[..., i]
        good = match[..., i] & use
        for key, value in dict(
            reached=int(approach[i]),
            tracked=(use & (a["ordinal"] >= i + 1)).sum() if relative else None,
            correct=good.sum(),
            coverage=good.sum() / max(1, approach[i]),
            missing=(use & ~fired[..., i]).sum(),
            wrong_action=wrong[..., i].sum(),
            late=(fired[..., i] & ~wrong[..., i] & ~match[..., i]).sum(),
            hits_uncovered=(
                (a["target"][..., i] >= 0) & (a["target"][..., i] < 5) & ~good
            ).sum(),
        ).items():
            result[prefix + key] = value
    return result


def compare_flights(relative, old):
    np.testing.assert_array_equal(relative["layouts"], old["layouts"])
    np.testing.assert_array_equal(relative["frame"], old["frame"])

    def stats(a):
        return dict(
            **endpoints(a),
            any_wrong=a["wrong"].any(-1).astype(float),
            any_missed=(eligible(a) & ~a["match"]).any(-1).astype(float),
        )

    r, s = stats(relative), stats(old)
    b = Paired((*relative["status"].shape, 1))
    return [dict(metric=k, **b.estimate((r[k] - s[k])[..., None])) for k in r]


def reliability(p, y):
    idx = np.minimum((p * 10).astype(int), 9)
    rows = []
    for i in range(10):
        mask = idx == i
        if mask.any():
            rows.append(
                dict(
                    bin=i,
                    n=mask.sum(),
                    forecast=p[mask].mean(),
                    observed=y[mask].mean(),
                )
            )
    return rows


def losses(mass, label):
    p = mass[..., :5].sum(-1)
    y = (label != 5).astype(float)
    cdf = mass[..., :5].cumsum(-1)
    ordered = ((cdf - (label[..., None] <= np.arange(5))) ** 2).mean(-1)
    inside = (label > 0) & (label < 5)
    return dict(
        brier=(p - y) ** 2,
        bias=p - y,
        logloss=-np.log(np.where(y, p, 1 - p).clip(1e-12, 1)),
        ranked=ordered,
        front_brier=(mass[..., 0] - (label == 0)) ** 2,
        inside_brier=(mass[..., 1:5].sum(-1) - inside) ** 2,
    )


def describe_risk(mass, label):
    if len(label) == 0 or not np.isin(label, np.arange(6)).all():
        raise ValueError("expected resolved decisions")
    if (
        mass.shape != (len(label), 6)
        or (mass < 0).any()
        or not np.allclose(mass.sum(1), 1, rtol=0, atol=1e-7)
    ):
        raise ValueError("invalid mass")
    p = mass[:, :5].sum(1)
    y = (label != 5).astype(float)
    bins = reliability(p, y)
    ece = sum(v["n"] * abs(v["forecast"] - v["observed"]) for v in bins) / len(y)
    auc = conditional_auc(y, p) if 0 < y.sum() < len(y) else None
    inside = (label > 0) & (label < 5)
    scores = {k: v.mean() for k, v in losses(mass, label).items()}
    return dict(
        n=len(y),
        observed=y.mean(),
        forecast=p.mean(),
        **scores,
        auc=auc,
        ece=ece,
        within_2pp=abs(scores["bias"]) <= 0.02,
        observed_inside=inside.mean(),
        forecast_inside=mass[:, 1:5].sum(1).mean(),
    ), bins


def full_predictions(a, models):
    use = valid(a)
    result = {}
    for name, net in models.items():
        mass = np.zeros((*use.shape, 6))
        mass[use] = net(a["state"][use]).mass
        result[name] = mass
    constant = np.zeros_like(mass)
    constant[use] = next(iter(models.values())).net["constant"]
    result["constant"] = constant
    return result


def risk_tables(a, preds):
    metrics, calibration, curve = [], [], []
    use = valid(a)
    for name, p in preds.items():
        for g, mask in (
            ("both", use),
            ("first", use & [True, False]),
            ("second", use & [False, True]),
        ):
            value, bins = describe_risk(p[mask], a["target"][mask])
            metrics.append(dict(model=name, gate=g, **value))
            calibration.extend(dict(model=name, gate=g, **v) for v in bins)
            for j in range(5):
                cdf = p[mask][:, : j + 1].sum(-1)
                truth = a["target"][mask] <= j
                curve.append(
                    dict(
                        model=name,
                        gate=g,
                        depth=j / 4,
                        forecast=cdf.mean(),
                        observed=truth.mean(),
                        brier=np.mean((cdf - truth) ** 2),
                    )
                )
    return metrics, calibration, curve


def summarize(draw, point):
    lo, hi = np.quantile(draw, [0.025, 0.975])
    return dict(delta=point, low=lo, high=hi, draws=len(draw))


def contrasts(a, preds, b, comparisons):
    use = valid(a)
    y = a["target"]
    scores = {name: losses(x, y) for name, x in preds.items()}
    denom = b.samples(use)
    if (denom <= 0).any():
        raise ValueError("empty bootstrap draw")
    rows = {}
    for first, ref in comparisons:
        for key, x in scores[first].items():
            if key == "bias":
                continue
            diff = x - scores[ref][key]
            point = diff[use].mean()
            draw = b.samples(np.where(use, diff, 0)) / denom
            rows[first, ref, key] = (point, draw)
    return rows


def summarize_pairs(effects):
    out = []
    for panel, items in effects.items():
        for (name, ref, key), (point, draw) in items.items():
            out.append(
                dict(
                    panel=panel,
                    model=name,
                    ref=ref,
                    metric=key,
                    **summarize(draw, point),
                )
            )
    return out


def matched_mean(items):
    """Equal family weights. Both families must share the same resampling indices."""
    return {
        key: (
            np.mean([v[key][0] for v in items], 0),
            np.mean([v[key][1] for v in items], 0),
        )
        for key in items[0]
    }
