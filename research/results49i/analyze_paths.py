"""Describe where frozen policies lose successful continuations in the 4.9I tree."""

import json

import numpy as np

from research.v4.twostep.audit import paths
from research.v4.twostep.data import read
from research.v4.twostep.execute import apply
from research.v4.twostep.freeze import freeze
from research.v4.twostep.physics import NOMINAL
from research.v4.twostep.study import ceiling


def analyze(split, cfg):
    base, tree = read(split)
    choices = paths(split, tree)
    row = tree["row"]
    r = np.arange(len(row))
    geometry = choices["geometry"][0]
    opportunity = ceiling(tree, geometry, cfg)
    joint = opportunity["requires_both"]
    win = tree["status"] == 1
    root_win = win.any(axis=(2, 3))
    last_win = win.any(axis=3)
    # Keep one representative index whenever the corresponding decision is absent.
    actual = (
        (tree["t2"] >= 0)[:, :, None, None] | (np.arange(6) == 0)[None, None, :, None]
    ) & ((tree["use"] >= 0)[..., None] | (np.arange(9) == NOMINAL))
    if not np.array_equal((win & actual).any(axis=(2, 3)), root_win):
        raise ValueError("padding changed which early actions can succeed")

    by_seed = []
    captured = np.zeros(len(row), bool)
    for seed, selected in enumerate(choices["cf"]):
        i, j, _ = selected.T
        success = apply(base, tree, selected)[0]["status"][row] == 1
        root_possible = root_win[r, i]
        last_possible = last_win[r, i, j.clip(min=0)]
        if np.any(success & ~last_possible) or np.any(last_possible & ~root_possible):
            raise ValueError("inconsistent continuation labels")
        first_miss = joint & ~root_possible
        last_miss = joint & root_possible & ~last_possible
        response_miss = joint & last_possible & ~success
        if np.any(last_miss & (j < 0)) or np.any(response_miss & (selected[:, 2] < 0)):
            raise ValueError("a missed decision was not reached")
        caught = joint & success
        captured |= caught
        lost = opportunity["geometry"] & ~success
        first_change = selected[:, 0] != geometry[:, 0]
        last_change = ~first_change & (selected[:, 1] != geometry[:, 1])
        response_change = ~(first_change | last_change) & (
            selected[:, 2] != geometry[:, 2]
        )
        if np.any(lost & ~(first_change | last_change | response_change)):
            raise ValueError("same path cannot change the outcome")
        by_seed.append(
            dict(
                seed=seed,
                joint_first_miss=int(first_miss.sum()),
                joint_last_miss=int(last_miss.sum()),
                joint_response_miss=int(response_miss.sum()),
                joint_captured=int(caught.sum()),
                lost_first_change=int((lost & first_change).sum()),
                lost_last_change=int((lost & last_change).sum()),
                lost_response_change=int((lost & response_change).sum()),
            )
        )
    return dict(
        split=split,
        joint=int(joint.sum()),
        joint_single_winning_root=int((joint & (root_win.sum(axis=1) == 1)).sum()),
        joint_median_winning_paths=float(
            np.median((win & actual).sum((1, 2, 3))[joint])
        ),
        joint_captured_any_seed=int(captured.sum()),
        cf=by_seed,
    )


if __name__ == "__main__":
    config = freeze()
    print(json.dumps([analyze(s, config) for s in ("test", "six")], indent=2))
