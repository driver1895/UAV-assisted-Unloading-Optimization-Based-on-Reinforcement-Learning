"""Paired layout inference, including reselection at the bootstrapped intervention quota."""

import numpy as np

from ..twostep.metrics import NAMES, DRAWS, aggregate, interval
from .compare import PRIMARY, budgets, errors, order, outcomes, reliability, quota
from .policy import VIEWS, earlier

ARMS = ("geometry", "summary", "history", "cal_history", "joint")
PAIRS = (
    ("joint", "geometry"),
    ("joint", "history"),
    ("joint", "summary"),
    ("joint", "cal_history"),
    ("cal_history", "geometry"),
    ("cal_history", "history"),
    ("history", "geometry"),
    ("summary", "geometry"),
)
RANKERS = ("history", "summary", "cal_history", "joint")


def selected_counts(weights, ranks, k):
    """Include repeated copies at the boundary only up to the requested quota."""
    if len(k) != len(weights) or weights.shape[1] != len(ranks) or (k < 0).any():
        raise ValueError("invalid resampling dimensions")
    # Most runs need only a short prefix of the full ordering. Revert to
    # the full order if any resample has insufficient copies in that prefix.
    length = min(len(ranks), int(k.max() + 8 * np.sqrt(k.max()) + 8))
    subset = ranks[:length]
    w = weights[:, subset]
    if (w.sum(1) < k).any():
        subset = ranks
        w = weights[:, ranks]
        if (w.sum(1) < k).any():
            raise ValueError("quota exceeds triggered layouts")
    before = w.cumsum(1, dtype=np.int32) - w
    selected = np.minimum(w, np.maximum(0, k[:, None] - before))
    return subset, selected


def summarize(point, columns):
    lo, hi = np.quantile(point[1:], [0.025, 0.975], axis=0)
    row = {}
    for i, name in enumerate(columns):
        row[name], row[name + "_lo"], row[name + "_hi"] = point[0, i], lo[i], hi[i]
    return row


def conditional(n, win, g, choices, old, draws=DRAWS, width=96):
    """Collapse nontriggers into one zero bin. All triggered rows retain their identity."""
    effects = outcomes(win, g, choices)
    index = {}
    scores = []
    for view in VIEWS:
        raw = choices[view]
        calibrated = choices["cal_" + view]
        np.testing.assert_array_equal(raw.action, calibrated.action)
        target = effects[view]
        a, b = errors(raw.p, target)
        c, d = errors(calibrated.p, target)
        bias = calibrated.p.astype(float) - target
        executed = raw.score > 0
        for key, active in (
            ("executed", executed),
            ("nominated", np.ones(len(g), bool)),
            ("earlier", executed & old),
            ("no_earlier", executed & ~old),
        ):
            index[view, key] = int(active.sum())
            scores.append(
                np.column_stack([active, c - a, d - b, bias]) * active[:, None]
            )
    scores = np.column_stack(scores)
    ranks = {name: order(choices[name].score) for name in RANKERS}
    events = {k: v.astype(float) for k, v in effects.items()}
    # On the history mask, compare new actions on exactly the original states.
    history_actions = np.column_stack(
        [events[k] for k in ("history", "joint", "summary")]
    )
    mass = np.r_[np.ones(len(g)), n - len(g)] / n
    rng = np.random.default_rng(49921)
    conditional_rows = []
    comparisons = {}
    for start in range(0, draws + 1, width):
        size = min(width, draws + 1 - start)
        weights = rng.multinomial(n, mass, size=size)[:, :-1].astype(np.int32)
        if start == 0:
            weights[0] = 1
        sums = (weights.astype(float) @ scores).reshape(size, len(index), 5)
        if (sums[:, :, 0] <= 0).any():
            raise ValueError("empty paired subset")
        conditional_rows.append(sums[:, :, 1:] / sums[:, :, :1])
        k = np.rint(PRIMARY * weights.sum(1)).astype(np.int32)
        if (k <= 0).any():
            raise ValueError("empty matched budget")
        counts = {}
        for name, ordering in ranks.items():
            i, used = selected_counts(weights, ordering, k)
            np.testing.assert_array_equal(used.sum(1), k)
            if name == "history":
                base, joint, summary = np.split(
                    used.astype(float) @ history_actions[i], 3, axis=1
                )
                counts["own", "history"] = base
                counts["history", "joint"] = joint
                counts["history", "summary"] = summary
            else:
                counts["own", name] = used.astype(float) @ events[name][i]
        for (mask, name), value in counts.items():
            for ref in ("geometry", "history"):
                if name == ref:
                    continue
                delta = value if ref == "geometry" else value - counts["own", "history"]
                net = delta[:, 0] - delta[:, 1]
                result = np.column_stack([delta, net]) / k[:, None]
                result = np.column_stack([result, net / n])
                comparisons.setdefault((mask, name, ref), []).append(result)
    values = np.concatenate(conditional_rows)
    calibration = [
        dict(
            view=view,
            subset=key,
            n=count,
            **summarize(
                values[:, i],
                ("brier_diff", "log_loss_diff", "cal_rescue_bias", "cal_loss_bias"),
            ),
        )
        for i, ((view, key), count) in enumerate(index.items())
    ]
    matched = [
        dict(
            mask=mask,
            method=name,
            ref=ref,
            rate=PRIMARY,
            k=round(PRIMARY * len(g)),
            **summarize(
                np.concatenate(records),
                ("rescue_rate", "loss_rate", "net_rate", "all_layouts_net"),
            ),
        )
        for (mask, name, ref), records in comparisons.items()
    ]
    for r in matched:
        m = "history" if r["mask"] == "history" else r["method"]
        selected = quota(choices[m].score, PRIMARY)
        total = effects[r["method"]][selected].sum(0)
        if r["ref"] == "history":
            total -= effects["history"][quota(choices["history"].score, PRIMARY)].sum(0)
        np.testing.assert_allclose(
            total, r["k"] * np.array([r["rescue_rate"], r["loss_rate"]])
        )
    return calibration, matched


def report(groups, roots, choices, lock, draws=DRAWS):
    idx = roots["row"]
    g = groups["geometry"]["choice"][idx, 0]
    n = len(groups["geometry"]["status"])
    win = roots["status"] == 1
    old = earlier(roots["history"])
    calibration, bins = reliability("confirm", win, g, choices, old)
    budget = budgets("confirm", win, g, choices)
    cal_ci, rank_ci = conditional(n, win, g, choices, old, draws=draws)
    values, _ = aggregate({a: [groups[a]] for a in ARMS}, draws=draws)
    base = groups["geometry"]["status"] == 1
    summary, pairs = [], []
    for arm in ARMS:
        results = groups[arm]
        success = results["status"] == 1
        changed = int((results["choice"][idx, 0] != g).sum())
        rescued = int((~base & success).sum())
        lost = int((base & ~success).sum())
        summary.append(
            dict(
                arm=arm,
                layouts=n,
                triggers=len(idx),
                changed=changed,
                rescued=rescued,
                lost=lost,
                net=rescued - lost,
                **dict(zip(NAMES, values[arm][0], strict=True)),
            )
        )
    for arm, ref in PAIRS:
        a, b = (groups[k]["status"] == 1 for k in (arm, ref))
        wins, losses = int((a & ~b).sum()), int((b & ~a).sum())
        deltas = interval(values[arm] - values[ref])
        np.testing.assert_allclose(
            deltas["success"] * n, wins - losses, atol=1e-9, rtol=0
        )
        pairs.append(dict(arm=arm, ref=ref, wins=wins, losses=losses, **deltas))

    by_rank = {(r["mask"], r["method"], r["ref"]): r for r in rank_ci}
    primary = next(
        r for r in cal_ci if r["view"] == "history" and r["subset"] == "executed"
    )
    steps = [bool(primary["brier_diff_hi"] < 0)]
    for m in ("own", "history"):
        entry = by_rank[m, "joint", "history"]
        steps.append(
            bool(steps[-1] and entry["loss_rate_hi"] < 0 and entry["net_rate_lo"] > 0)
        )
    steps.append(
        bool(steps[-1] and by_rank["own", "joint", "geometry"]["net_rate_lo"] > 0)
    )
    accepted = bool(
        lock["selection"]["dev_pass"]
        and pairs[0]["gate"]
        and pairs[0]["collision_hi"] <= 0
    )
    return dict(
        summary=summary,
        pairs=pairs,
        calibration=calibration,
        reliability=bins,
        budgets=budget,
        calibrated_ci=cal_ci,
        matched_ci=rank_ci,
    ), dict(
        draws=draws,
        development_pass=lock["selection"]["dev_pass"],
        ordered_tests_passed=steps,
        deployment_accepted=accepted,
    )
