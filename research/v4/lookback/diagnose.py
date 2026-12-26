"""Development-only attribution. No threshold or weight is fitted on these outcomes."""

import numpy as np
import torch

from ..conditional.spec import store
from ..intervention.paired import conditional_auc
from ..timing.control import PRE
from ..twostep.data import read
from ..twostep.physics import A
from ..twostep.policy import encode, rule
from ..twostep.world import design
from ..uplift.develop import ROOT as J, verify, geometric_continuations
from ..uplift.policy import load_models, LOSS, RESCUE
from ..window.score import write
from .branches import FUTURES
from .collect import ROOT, read_history


def labels(win, geometry):
    baseline = win[np.arange(len(win)), geometry]
    other = np.arange(A) != geometry[:, None]
    return baseline, ~baseline & win.any(1), other


@torch.inference_mode()
def prior_probs(x):
    features = torch.from_numpy(encode(x, 0))
    p = torch.stack([m(features).softmax(-1) for m in load_models(J)]).mean(0)
    return p.numpy()[:, :, [RESCUE, LOSS]]


def cost_score(probs, geometry, penalty=2.0):
    score = probs[:, :, 0] - penalty * probs[:, :, 1]
    score[np.arange(len(score)), geometry] = -np.inf
    return score


def ranking(win, geometry, scores):
    baseline, opportunity, _ = labels(win, geometry)
    order = np.argsort(-scores, axis=1, kind="stable")[:, :-1]
    ranked = np.take_along_axis(win, order, axis=1)
    if np.any((geometry[:, None] == order)):
        raise ValueError("ranked the baseline as a candidate")
    return dict(
        available=int(opportunity.sum()),
        top1=int(ranked[opportunity, 0].sum()),
        top3=int(ranked[opportunity, :3].any(1).sum()),
        forced_loss=int((baseline & ~ranked[:, 0]).sum()),
        opportunity_auc=float(conditional_auc(opportunity.astype(int), scores.max(1))),
    )


def compare(win, g, probs, threshold):
    base, opportunity, alt = labels(win, g)
    rows = np.arange(len(g))
    records = []
    for weight in (2, 1, 0):
        scores = cost_score(probs, g, weight)
        candidate = scores.argmax(1)
        passed = scores.max(1) > threshold
        success = win[rows, candidate]
        right = opportunity & success
        rescued = right & passed
        lost = base & passed & ~success
        blocked = right & ~passed
        miss = opportunity & ~success
        np.testing.assert_array_equal(miss | rescued | blocked, opportunity)
        records.append(
            dict(
                loss_weight=weight,
                **ranking(win, g, scores),
                threshold=threshold,
                permitted=int(passed.sum()),
                permitted_opportunities=int((passed & opportunity).sum()),
                ranking_miss=int(miss.sum()),
                threshold_miss=int(blocked.sum()),
                rescued=int(rescued.sum()),
                lost=int(lost.sum()),
                predicted_rescue=float(probs[rows, candidate, 0][passed].sum()),
                predicted_loss=float(probs[rows, candidate, 1][passed].sum()),
            )
        )
    return records, dict(
        uniform_rescued=float((win & alt & ~base[:, None]).sum() / (A - 1)),
        uniform_lost=float((~win & alt & base[:, None]).sum() / (A - 1)),
    )


def ambiguity(status, last_service, geometry):
    # The persistent queue stays in its old bin with probability 13/15.
    # Every other bin has mass 1/15. Integrate both unknown requests exactly.
    first, last = FUTURES.T
    mass = (1 + 12 * (last_service[:, None] == first)) * (1 + 12 * (first == last))
    np.testing.assert_array_equal(mass.sum(1), 225)
    win = status == 1
    possible = win.any(2)
    same_action = (win | ~possible[:, :, None]).all(1).any(1)
    fixed_value = (mass[:, :, None] * win).sum(1)
    informed = (mass * possible).sum(1)
    gap = informed - fixed_value.max(1)
    np.testing.assert_array_equal(gap > 0, ~same_action)
    geom = win[np.arange(len(win)), :, geometry]
    rescue = ~geom[:, :, None] & win
    harm = geom[:, :, None] & ~win
    return dict(
        prefixes=len(win),
        any_action_flips=int((win.any(1) & ~win.all(1)).any(1).sum()),
        geometry_flips=int((geom.any(1) & ~geom.all(1)).sum()),
        same_action_rescues_and_harms=int((rescue.any(1) & harm.any(1)).any(1).sum()),
        requires_future=int((gap > 0).sum()),
        best_fixed_expected=float(fixed_value.max(1).sum() / 225),
        future_informed_expected=float(informed.sum() / 225),
        inaccessible_expected=float(gap.sum() / 225),
        inaccessible_triggered_pp=float(gap.mean() * 100 / 225),
    )


def main():
    torch.set_num_threads(1)
    lock = verify(J)
    cfg = lock["cfg"]
    _, tree = read("valid")
    saved = read_history("valid")
    row = tree["row"]
    np.testing.assert_array_equal(row, saved["row"])
    x = tree["x1"]
    g = rule(x, 0, cfg)
    win = geometric_continuations(tree, cfg)["status"] == 1
    probs = prior_probs(x)
    records, uniform = compare(win, g, probs, lock["threshold"])
    write("j_ranking.csv", records, ROOT)
    last = design("valid")["plan"][row, -3]
    result = ambiguity(saved["status"], last, g)
    counts = x[:, [PRE.index("count_y"), PRE.index("count_z")]]
    result.update(
        **uniform,
        single_second_gate=int((counts.max(1) == 1).sum()),
        earlier_second_gate=int((saved["history"][:, :, 7] == 2).any(1).sum()),
        unique_summary_vectors=len(np.unique(encode(x, 0), axis=0)),
        natural_continuations_checked=len(win) * A,
    )
    store(ROOT / "ambiguity.json", result)
    print(records[0], result)


if __name__ == "__main__":
    main()
