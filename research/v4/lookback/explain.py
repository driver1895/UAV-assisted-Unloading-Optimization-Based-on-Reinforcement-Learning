"""Post hoc policy accounting, isolated from fitting and the registered tests."""

import numpy as np
import torch

from ..conditional.spec import store
from ..twostep.policy import rule
from ..twostep.world import design as development_design, sha
from ..window.score import write
from .branches import FUTURES
from .collect import ROOT, read_history
from .confirm import design, unpack
from .develop import development
from .diagnose import cost_score, labels, prior_probs
from .evaluate import brier
from .freeze import verify_lock
from .policy import load, predict, VIEWS


def calibration(split, name, win, g, p):
    base, _, _ = labels(win, g)
    scores = cost_score(p, g, 1)
    proposed = scores.argmax(1)
    k = np.flatnonzero(scores.max(1) > 0)
    success = win[k, proposed[k]]
    expected = p[k, proposed[k]].astype(float).sum(0)
    return dict(
        split=split,
        view=name,
        triggers=len(win),
        selected=len(k),
        brier=brier(win, g, p).mean(),
        predicted_rescue=expected[0],
        predicted_loss=expected[1],
        rescued=int((~base[k] & success).sum()),
        lost=int((base[k] & ~success).sum()),
    )


def split_decisions(win, g, probs):
    r = np.arange(len(g))
    ref = win[r, g]
    scores = {view: cost_score(p, g, 1) for view, p in probs.items()}
    rows = []
    for rank, action_score in scores.items():
        for gate, mask_score in scores.items():
            action = np.where(mask_score.max(1) > 0, action_score.argmax(1), g)
            ok = win[r, action]
            rows.append(
                dict(
                    rank=rank,
                    gate=gate,
                    changed=int((action != g).sum()),
                    rescued=int((ok & ~ref).sum()),
                    lost=int((~ok & ref).sum()),
                    net=int(ok.sum() - ref.sum()),
                )
            )
    return rows


def revisit_misses(status, geometry, proposed, original):
    """Keep the actual 4.9J ranking fixed across all futures of an original miss."""
    win = status == 1
    i = np.arange(len(win))
    observed = win[i, original]
    opportunity = ~observed[i, geometry] & observed.any(1)
    miss = opportunity & ~observed[i, proposed]
    g = win[i, :, geometry]
    p = win[i, :, proposed]
    can_win = win.any(2)
    shared = (win | ~can_win[..., None]).all(1).any(1)
    dominated = win.all(1).any(1) & ~g.any(1) & ~p.any(1)
    rescue = (~g & p).any(1)
    harm = (g & ~p).any(1)
    return dict(
        original_opportunities=int(opportunity.sum()),
        original_misses=int(miss.sum()),
        missed_always_rescuable_both_always_fail=int((miss & dominated).sum()),
        missed_no_common_winner=int((miss & ~shared).sum()),
        missed_proposal_can_rescue=int((miss & rescue).sum()),
        missed_proposal_can_rescue_and_harm=int((miss & rescue & harm).sum()),
    )


def future_gap(cfg, threshold):
    """Contrast each fixed J choice with two hindsight maxima on the same draws."""
    _, branches, row, x, _ = development("valid", cfg)
    g = rule(x, 0, cfg)
    q = cost_score(prior_probs(x), g, 2)
    actual = np.where(q.max(1) > threshold, q.argmax(1), g)
    plans = development_design("valid")["plan"][row]
    last = plans[:, -3]
    observed = (plans[:, None, -2:] == FUTURES).all(2)
    np.testing.assert_array_equal(observed.sum(1), 1)
    first, second = FUTURES.T
    probabilities = (
        (1 + 12 * (last[:, None] == first)) * (1 + 12 * (first == second)) / 225
    )
    with np.load(ROOT / "repeated.npz", allow_pickle=False) as d:
        np.testing.assert_array_equal(d["row"], row)
        motion = np.searchsorted(row, d["motion_row"])
        np.testing.assert_array_equal(row[motion], d["motion_row"])
        data = [
            (
                "service",
                read_history("valid")["status"],
                np.arange(len(row)),
                probabilities,
            ),
            ("noise", d["noise"], np.arange(len(row)), 1 / d["noise"].shape[1]),
            ("motion", d["motion"], motion, 1 / d["motion"].shape[1]),
        ]
    rows = []
    for source, status, idx, weight in data:
        original = (
            observed.argmax(1) if source == "service" else np.zeros(len(idx), int)
        )
        np.testing.assert_array_equal(
            status[np.arange(len(idx)), original], branches["status"][idx]
        )
        misses = revisit_misses(status, g[idx], q[idx].argmax(1), original)
        win = status == 1
        weights = np.broadcast_to(weight, status.shape[:2])
        matrix = (win * weights[..., None]).sum(1)
        informed = (win.any(2) * weights).sum()
        fixed = matrix.max(1).sum()
        ref = matrix[np.arange(len(idx)), g[idx]].sum()
        j = matrix[np.arange(len(idx)), actual[idx]].sum()
        rows.append(
            dict(
                source=source,
                prefixes=len(idx),
                geometry=ref,
                j=j,
                best_fixed=fixed,
                future_informed=informed,
                hidden_future_gap=informed - fixed,
                fixed_oracle_gap=fixed - j,
                **misses,
            )
        )
    return rows


def main():
    torch.set_num_threads(1)
    lock = verify_lock(ROOT)
    cfg = lock["cfg"]
    write("future_gap.csv", future_gap(cfg, lock["j_threshold"]), ROOT)
    evidence = []
    for split in ("train", "valid"):
        _, branches, _, x, history = development(split, cfg)
        win = branches["status"] == 1
        g = rule(x, 0, cfg)
        for view in VIEWS:
            models = load(ROOT, lock["selection"]["head"], view)
            evidence.append(
                calibration(split, view, win, g, predict(models, x, history, view))
            )
    _, roots, groups = unpack(
        ROOT / "confirm_raw.npz", sha(ROOT / "lock.json"), design()
    )
    win = roots["status"] == 1
    g = groups["geometry"]["choice"][roots["row"], 0]
    probs = {v: roots[v + "_p"] for v in VIEWS}
    for view in VIEWS:
        evidence.append(calibration("confirm", view, win, g, probs[view]))
    write("selected_calibration.csv", evidence, ROOT)
    rows = split_decisions(win, g, probs)
    write("swap.csv", rows, ROOT)
    a, b, c, d = [r["net"] for r in rows]
    # Average the two possible replacement orders. This is accounting,
    # not a claim that the two decision components act independently.
    attribution = dict(
        rank_change=(c - a + d - b) / 2,
        acceptance_change=(b - a + d - c) / 2,
        net_change=d - a,
    )
    store(ROOT / "attribution.json", attribution)
    print(attribution)


if __name__ == "__main__":
    main()
