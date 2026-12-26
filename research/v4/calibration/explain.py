"""Descriptive analyses of frozen choices. No new policy selection or threshold search."""

import numpy as np
import torch

from ..conditional.spec import store
from ..conditional.cost import severity
from ..twostep.physics import SPEED
from ..twostep.world import SOURCE
from ..window.score import write
from .compare import RATES, count, errors, outcomes, quota
from .demo import verified_data
from .freeze import ROOT
from .policy import earlier


def swap(effects, masks):
    rows = []
    for rank in ("history", "joint"):
        for source in ("history", "joint"):
            stats = count(effects[rank], masks[source])
            rows.append(dict(nomination=rank, intervention=source, **stats))
    totals = {}
    for key in ("rescued", "lost", "net"):
        a, b, c, d = [row[key] for row in rows]
        totals[key] = dict(
            fixed_history_mask=c - a,
            fixed_joint_mask=d - b,
            ranking=(c - a + d - b) / 2,
            selection=(b - a + d - c) / 2,
            interaction=d - b - c + a,
            total=d - a,
        )
    return rows, totals


def accepted(choices, effects, masks):
    original, calibrated = masks["history"], masks["cal_history"]
    result = []
    for name, used in (
        ("original", original),
        ("retained", original & calibrated),
        ("withdrawn", original & ~calibrated),
        ("added", calibrated & ~original),
        ("after_calibration", calibrated),
        ("joint", masks["joint"]),
    ):
        # Raw and calibrated estimates target exactly the same nominated action.
        # Joint nominations can differ, so only score their own probability.
        options = ("joint",) if name == "joint" else ("history", "cal_history")
        for option in options:
            target = effects[option]
            p = choices[option].p[used].astype(float)
            brier, nll = errors(p, target[used])
            result.append(
                dict(
                    subset=name,
                    estimator=option,
                    **count(target, used),
                    predicted_rescue=p[:, 0].sum(),
                    predicted_loss=p[:, 1].sum(),
                    predicted_net=(p[:, 0] - p[:, 1]).sum(),
                    brier=brier.mean() if len(p) else "",
                    log_loss=nll.mean() if len(p) else "",
                )
            )
    return result


def diagnostics(roots, s, choices, effects, masks, g):
    old = earlier(roots["history"])
    seen = np.isin(s["panels"][roots["row"]], SOURCE)
    win = roots["status"] == 1
    raw = choices["history"]
    own = quota(raw.score, 0.20)
    joint = quota(choices["joint"].score, 0.20)
    r = np.arange(len(old))
    base = win[r, g]
    available = ~base & win.any(1)
    rows = []
    for name, subset in (
        ("all", np.ones(len(old), bool)),
        ("earlier", old),
        ("no_earlier", ~old),
        ("training_families", seen),
        ("other_families", ~seen),
    ):
        fixed = masks["history"] & subset
        labels = effects["history"][fixed]
        before = errors(raw.p[fixed], labels)[0]
        after = errors(choices["cal_history"].p[fixed], labels)[0]
        for method in ("history", "cal_history", "joint"):
            active = masks[method] & subset
            props = choices[method]
            common = count(effects[method], own & subset)
            row = dict(
                subset=name,
                method=method,
                triggers=int(subset.sum()),
                executed_by_history=int(fixed.sum()),
                fixed_brier_change=(after - before).mean(),
                opportunities=int((available & subset).sum()),
                ranked_rescues=int((available & subset & win[r, props.action]).sum()),
                **count(effects[method], active),
                **{"common_" + k: v for k, v in common.items()},
                joint_mask_size=int((joint & subset).sum()),
            )
            rows.append(row)
    return rows


def loss_breakdown(groups):
    """Separate outcome reversals from speed changes on two failed flights."""
    reference, candidate = groups["geometry"], groups["joint"]
    a, b = reference["choice"][:, 0], candidate["choice"][:, 0]
    changed = a != b
    if np.any(changed & ((a < 0) | (b < 0))):
        raise ValueError("trigger mismatch")
    delta = np.zeros(len(a))
    delta[changed] = SPEED[b[changed]] - SPEED[a[changed]]
    win_a, win_b = reference["status"] == 1, candidate["status"] == 1
    loss = severity(candidate["status"], candidate["speed"]) - severity(
        reference["status"], reference["speed"]
    )
    np.testing.assert_array_equal(loss[~changed], 0)
    rows = []
    for group, mask in (
        ("all", changed),
        ("faster", delta > 0),
        ("slower", delta < 0),
        ("same_speed", changed & (delta == 0)),
    ):
        for result, event in (
            ("rescued", ~win_a & win_b),
            ("lost", win_a & ~win_b),
            ("both_failed", ~win_a & ~win_b),
            ("both_passed", win_a & win_b),
        ):
            active = mask & event
            rows.append(
                dict(
                    speed_command=group,
                    outcome=result,
                    n=int(active.sum()),
                    geometry_speed=reference["speed"][active].mean()
                    if active.any()
                    else "",
                    joint_speed=candidate["speed"][active].mean()
                    if active.any()
                    else "",
                    both_collided=int(
                        (
                            active
                            & (reference["status"] == 2)
                            & (candidate["status"] == 2)
                        ).sum()
                    ),
                    loss_sum=loss[active].sum(),
                    mean_loss_contribution=loss[active].sum() / len(loss),
                )
            )
    for part in (rows[:4], rows[4:]):
        np.testing.assert_equal(sum(r["n"] for r in part), changed.sum())
        np.testing.assert_allclose(
            sum(r["mean_loss_contribution"] for r in part), loss.mean()
        )
    return rows


def main():
    torch.set_num_threads(1)
    _, _, s, roots, groups, choices = verified_data()
    idx = roots["row"]
    g = groups["geometry"]["choice"][idx, 0]
    effects = outcomes(roots["status"] == 1, g, choices)
    masks = {
        method: groups[method]["choice"][idx, 0] != g
        for method in ("history", "cal_history", "joint")
    }
    for name, mask in masks.items():
        hit = groups[name]["status"] == 1
        ref = groups["geometry"]["status"] == 1
        stats = count(effects[name], mask)
        if (
            stats["rescued"] != (hit & ~ref).sum()
            or stats["lost"] != (ref & ~hit).sum()
        ):
            raise ValueError("counterfactual and flight records differ")
    rows, decomposition = [], {}
    for rate in (*RATES, "live"):
        selected = (
            masks
            if rate == "live"
            else {
                method: quota(choices[method].score, rate)
                for method in ("history", "joint")
            }
        )
        part, totals = swap(effects, selected)
        rows.extend(dict(rate=rate, **r) for r in part)
        decomposition[str(rate)] = totals
    write("swap.csv", rows, ROOT)
    store(ROOT / "decomposition.json", decomposition)
    write("reselection.csv", accepted(choices, effects, masks), ROOT)
    write("strata.csv", diagnostics(roots, s, choices, effects, masks, g), ROOT)
    write("loss_breakdown.csv", loss_breakdown(groups), ROOT)
    print("20% matched intervention", decomposition["0.2"]["net"])
    print("online thresholds", decomposition["live"]["net"])


if __name__ == "__main__":
    main()
