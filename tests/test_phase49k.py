"""Protect causal receipt alignment, paired evaluation and frozen selection in 4.9K."""

from types import SimpleNamespace
import unittest

import numpy as np
import torch

from research.v4.lookback import confirm, develop
from research.v4.lookback.branches import FUTURES
from research.v4.lookback.collect import ROOT, read_history
from research.v4.lookback.diagnose import ambiguity, compare
from research.v4.lookback.evaluate import brier
from research.v4.lookback.explain import revisit_misses
from research.v4.lookback.freeze import verify_lock
from research.v4.lookback.policy import features, pick, predict, load
from research.v4.lookback.records import Receipts
from research.v4.lookback.repeat import continuations
from research.v4.twostep import world
from research.v4.twostep.data import read
from research.v4.uplift.confirm import design as prior_design
from research.v4.window.world import random_acceleration


class CausalHistory(unittest.TestCase):
    def test_prior_receipts_skip_latest_and_unavailable_axes(self):
        memory = Receipts(2)
        obs = SimpleNamespace(
            time=np.zeros(2),
            age=np.full(2, 0.2),
            active=np.ones(2, bool),
            fresh=np.array([True, False]),
            known=np.ones(2, bool),
            gate=np.ones(2, int),
            xyz=np.zeros((2, 3)),
            vel=np.zeros((2, 3)),
            center=np.zeros((2, 2)),
            quality=np.ones((2, 2)),
            track_age=np.array([[0.2, 0.5], [0.2, 0.2]]),
            available=np.ones((2, 2), bool),
        )
        for i in range(5):
            obs.time[:] = 1 + 0.5 * i
            obs.vel[:, 0] = i
            memory.observe(obs)
        past = memory.previous(obs, np.arange(2))
        np.testing.assert_array_equal(past[0, :, 4], [3, 2, 1])
        np.testing.assert_allclose(past[0, :, 0], [0.7, 1.2, 1.7])
        np.testing.assert_array_equal(past[0][:, [9, 11, 13]], 0)
        np.testing.assert_array_equal(past[1], 0)
        obs.time += 0.05
        obs.fresh[:] = False
        memory.observe(obs)
        np.testing.assert_allclose(
            memory.previous(obs, [0])[0, :, 0], [0.75, 1.25, 1.75]
        )

    def test_future_innovations_preserve_the_physical_prefix(self):
        seed, tick = 53000123, 680
        original = random_acceleration(seed)[:, 1]
        sample = continuations(seed, tick)
        np.testing.assert_allclose(sample[0], original, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            sample[:, : tick + 1],
            np.broadcast_to(original[: tick + 1], sample[:, : tick + 1].shape),
            atol=1e-12,
            rtol=0,
        )
        self.assertGreater(
            np.abs(sample[1, tick + 1 :] - original[tick + 1 :]).max(), 0.1
        )

    def test_layout_separation_and_sensor_balance(self):
        fresh = confirm.design()
        for old in [prior_design(), *(world.design(k) for k in world.SPLITS)]:
            self.assertFalse(np.intersect1d(fresh["keys"], old["keys"]).size)
        self.assertEqual(len(np.unique(fresh["keys"])), confirm.N)
        for panel in world.PANELS:
            for condition in range(4):
                mask = (fresh["panels"] == panel) & (fresh["codes"] == condition)
                np.testing.assert_array_equal(mask.reshape(-1, world.BLOCK).sum(1), 5)


class PairedDecision(unittest.TestCase):
    def test_original_misses_under_alternative_futures(self):
        # Row 0 has a single robust rescue. Row 1 requires different actions
        # and its original runner-up can both rescue and harm the reference.
        # Row 2 is a success for geometry in its original future.
        status = np.full((3, 3, 9), 2)
        status[0, :, 2] = 1
        status[1, np.arange(3), [1, 2, 0]] = 1
        status[2, 0, 0] = 1
        result = revisit_misses(
            status, np.zeros(3, int), np.ones(3, int), np.array([0, 1, 0])
        )
        self.assertEqual(result["original_misses"], 2)
        self.assertEqual(result["missed_always_rescuable_both_always_fail"], 1)
        self.assertEqual(result["missed_no_common_winner"], 1)
        self.assertEqual(result["missed_proposal_can_rescue_and_harm"], 1)

    def test_inaccessible_maximum_requires_disjoint_winning_sets(self):
        status = np.full((2, len(FUTURES), 9), 2)
        status[:, 0, 1] = 1
        status[:, 1, 2] = 1
        status[1, 0, 2] = 1
        result = ambiguity(status, np.full(2, world.SERVICE[0]), np.array([1, 1]))
        self.assertEqual(result["requires_future"], 1)
        self.assertEqual(result["same_action_rescues_and_harms"], 1)
        self.assertAlmostEqual(result["inaccessible_expected"], 13 / 225)

    def test_weighted_errors_and_brier_exclude_the_reference(self):
        win = np.zeros((4, 9), bool)
        win[:3, 1] = True
        g = np.zeros(4, int)
        p = np.zeros((4, 9, 2))
        p[:, 0, 0] = 1.0
        p[:, 1, 0] = [0.03, 0.12, 0.15, 0.0]
        p[1, 2, 0] = 0.5
        row = compare(win, g, p, 0.04)[0][0]
        self.assertEqual(
            [row[k] for k in ("ranking_miss", "threshold_miss", "rescued")], [1, 1, 1]
        )
        self.assertAlmostEqual(brier(win, g, p)[0], 2 * 0.97**2 / 8)
        np.testing.assert_array_equal(pick(p, g, 0.03), [0, 2, 1, 0])

    def test_matched_summary_masks_history_and_online_batch_is_stable(self):
        lock = verify_lock(ROOT)
        self.assertEqual(lock["selection"], develop.selection(ROOT))
        _, tree = read("valid")
        x = tree["x1"][:175]
        h = read_history("valid")["history"][:175]
        np.testing.assert_array_equal(
            features(x, h, "summary"), features(x, -h, "summary")
        )
        self.assertFalse(
            np.array_equal(features(x, h, "history"), features(x, -h, "history"))
        )
        model = load(ROOT, lock["selection"]["head"], "history")
        prev = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            batch = predict(model, x, h, "history")
            for i in (0, 127, 153):
                solo = predict(model, x[i : i + 1], h[i : i + 1], "history")
                np.testing.assert_array_equal(solo[0], batch[i])
        finally:
            torch.set_num_threads(prev)


if __name__ == "__main__":
    unittest.main()
