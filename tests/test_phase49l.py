"""Isolation, calibration, exact matched budgets and causal execution of AeroNav 4.9L."""

import unittest

import numpy as np
import torch

from research.v4.calibration import compare, confirm, crossfit, logit, policy, report
from research.v4.calibration.explain import swap
from research.v4.calibration.timing import estimates
from research.v4.calibration.freeze import ROOT, read, verify
from research.v4.lookback import confirm as previous
from research.v4.lookback.develop import development
from research.v4.twostep import world
from research.v4.twostep.policy import rule
from research.v4.uplift.confirm import design as earlier_design


class LayoutIsolation(unittest.TestCase):
    def test_complete_disjoint_simulation_blocks(self):
        data = crossfit.checked(ROOT)
        labels = data["layout_fold"]
        self.assertEqual(len(labels), 12800)
        np.testing.assert_array_equal(np.bincount(labels), np.full(5, 2560))
        self.assertTrue((np.ptp(labels.reshape(-1, world.BLOCK), axis=1) == 0).all())
        self.assertEqual(len(crossfit.omissions()), 15)
        for i in range(crossfit.FOLDS):
            in_fold = data["fold"] == i
            # The entire outer test fold is blank in that fold's calibrator inputs.
            self.assertFalse(data["inner"][i, in_fold].any())
            self.assertTrue((data["inner"][i, ~in_fold] > 0).all())
            for j in range(crossfit.FOLDS):
                if i == j:
                    continue
                complement = np.flatnonzero((labels != i) & (labels != j))
                samples = data["row"][data["fold"] == j]
                self.assertFalse(np.intersect1d(samples, complement).size)
                self.assertFalse((labels[complement] == i).any())
        self.assertRaises(ValueError, crossfit.partition, 801)

    def test_new_layout_keys_and_balance(self):
        fresh = confirm.design()
        self.assertEqual(len(np.unique(fresh["keys"])), 38400)
        for old in [
            previous.design(),
            earlier_design(),
            *(world.design(s) for s in world.SPLITS),
        ]:
            self.assertFalse(np.intersect1d(fresh["keys"], old["keys"]).size)
        self.assertTrue((fresh["budget"] == 8).all())
        for panel in world.PANELS:
            for code in range(4):
                selected = (fresh["panels"] == panel) & (fresh["codes"] == code)
                np.testing.assert_array_equal(
                    selected.reshape(-1, world.BLOCK).sum(1), 5
                )

    def test_diagnostic_only_selection(self):
        frozen = verify(ROOT)
        entry = frozen["selection"]
        self.assertFalse(entry["dev_pass"])
        self.assertEqual(entry["candidate"], "joint")
        self.assertEqual(entry["rate"], 0.20)
        self.assertAlmostEqual(entry["threshold"], 0.0030726192509139237, places=14)


class Calibration(unittest.TestCase):
    def test_neutral_logit_and_layout_weighting(self):
        x = np.zeros((20, 2))
        y = np.zeros((20, 2))
        y[:2, 0] = 1
        y[2:7, 1] = 1
        model = logit.fit(x, y)
        np.testing.assert_allclose(logit.apply(model, x[:1]), [[0.10, 0.25]])
        x[:, 1] = np.arange(20) % 7
        x[:, 0] = np.sin(np.arange(20))
        a = logit.fit(x, y)
        b = logit.fit(x.repeat(8, axis=0), y.repeat(8, axis=0), per_layout=8)
        np.testing.assert_allclose(logit.apply(a, x), logit.apply(b, x), atol=1e-10)
        self.assertRaises(ValueError, logit.fit, x, np.zeros_like(y))
        self.assertRaises(ValueError, logit.odds, np.array([[0.7, 0.6]]))

    def test_probabilities_and_scores_include_unchanged_outcomes(self):
        p = np.array([[0.2, 0.3], [0.8, 0.1], [0.1, 0.6]])
        y = np.array([[0, 0], [1, 0], [0, 1]], bool)
        brier, nll = compare.errors(p, y)
        np.testing.assert_allclose(brier, [0.38, 0.06, 0.26])
        np.testing.assert_allclose(nll, -np.log([0.5, 0.8, 0.6]))
        recovered = logit.normalize(logit.odds(p))[0]
        np.testing.assert_allclose(recovered, p)

    def test_tie_and_strict_threshold(self):
        p = np.full((2, 9, 2), 0.125)
        p[:, 1, 0] = 0.875
        p[:, [2, 4], 0] = 0.25
        g = np.array([1, 0])
        c = policy.best(p, g)
        np.testing.assert_array_equal(c.action, [2, 1])
        np.testing.assert_array_equal(c.choose(g, 0.125), [1, 1])
        with self.assertRaises(ValueError):
            policy.Controller(None, None, None, "joint", np.nan)

    def test_development_votes_are_identical_online_and_in_batches(self):
        cfg = verify(ROOT)["cfg"]
        fitted = read(ROOT / "models.json")
        _, _, _, x, h = development("valid", cfg)
        x, h = x[:152], h[:152]
        networks = policy.models()
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            p = policy.probabilities(networks, x, h)
            g = rule(x, 0, cfg)
            choices = policy.propose(fitted, p, g, x, h)
            for view in policy.VIEWS:
                np.testing.assert_array_equal(
                    choices[view].action, choices["cal_" + view].action
                )
            for key in policy.CANDIDATES:
                controller = policy.Controller(cfg, networks, fitted, key, 0.0)
                expected = choices[key].choose(g, 0.0)
                for i in (0, 1, 85, 127, 128, 151):
                    controller.previous = h[i : i + 1]
                    actual = controller.choose(x[i : i + 1], 0)
                    np.testing.assert_array_equal(actual, expected[i : i + 1])
                controller.previous = None
                np.testing.assert_array_equal(controller.choose(x, 1), rule(x, 1, cfg))
        finally:
            torch.set_num_threads(threads)


class MatchedIntervention(unittest.TestCase):
    def test_swapping_decisions_preserves_the_total(self):
        effects = {
            "history": np.array([[0, 1], [0, 1], [1, 0]], bool),
            "joint": np.array([[0, 0], [0, 0], [1, 0]], bool),
        }
        masks = {
            "history": np.array([True, True, False]),
            "joint": np.array([False, True, True]),
        }
        table, totals = swap(effects, masks)
        self.assertEqual([v["net"] for v in table], [-2, 0, 0, 1])
        self.assertEqual(totals["net"]["total"], 3)
        for values in totals.values():
            self.assertEqual(values["ranking"] + values["selection"], values["total"])
        self.assertEqual(totals["net"]["interaction"], -1)

    def test_projected_timing_is_relative_to_reference(self):
        cfg = verify(ROOT)["cfg"]
        _, _, _, x, _ = development("valid", cfg)
        x = x[:60]
        g = rule(x, 0, cfg)
        t = estimates(x, g, cfg)
        self.assertEqual(t.shape, (60, 9, 20))
        np.testing.assert_array_equal(t[np.arange(len(x)), g], 0)
        np.testing.assert_array_equal(t[:, :, 10:], abs(t[:, :, :10]))
        np.testing.assert_array_equal(t[:1], estimates(x[:1], g[:1], cfg))

    def test_quota_with_ties_and_duplicates(self):
        score = np.array([2.0, 2.0, 0.0, 2.0, 3.0])
        np.testing.assert_array_equal(
            compare.quota(score, 0.4), [True, False, False, False, True]
        )
        w = np.array([[4, 0, 0, 1, 1], [0, 0, 4, 1, 0], [1, 1, 0, 0, 4]])
        limits = np.array([3, 3, 1])
        ids, counts = report.selected_counts(w, compare.order(score), limits)
        full = np.zeros_like(w)
        full[:, ids] = counts
        np.testing.assert_array_equal(
            full, [[2, 0, 0, 0, 1], [0, 0, 2, 1, 0], [0, 0, 0, 0, 1]]
        )
        self.assertRaises(ValueError, compare.quota, score, 1.1)
        self.assertRaises(ValueError, compare.order, np.array([np.nan]))

    def test_fast_prefix_matches_full_resort_on_resampled_episodes(self):
        rng = np.random.default_rng(21)
        score = rng.integers(8, size=580)
        w = rng.multinomial(len(score), np.full(len(score), 1 / len(score)), size=31)
        # Force the prefix fallback by putting all weight on the last layout in rank order.
        w[0] = 0
        w[0, compare.order(score)[-1]] = len(score)
        for weights in (w, w[1:]):
            limits = np.rint(weights.sum(1) * 0.2).astype(int)
            ii, selected = report.selected_counts(weights, compare.order(score), limits)
            full = np.zeros_like(weights)
            full[:, ii] = selected
            for j, row in enumerate(weights):
                samples = np.repeat(np.arange(len(score)), row)
                chosen = samples[
                    np.argsort(-score[samples], kind="stable")[: limits[j]]
                ]
                np.testing.assert_array_equal(
                    full[j], np.bincount(chosen, minlength=len(score))
                )

    def test_selection_and_ranking_have_separate_masks(self):
        n = 10
        g = np.zeros(n, int)
        win = np.zeros((n, 9), bool)
        win[0, 0] = win[0, 2] = win[1, 2] = True
        prediction = policy.Proposal(np.ones(n, int), np.tile([0.4, 0.2], (n, 1)))
        shifted = policy.Proposal(
            np.full(n, 2), np.column_stack([np.arange(n) / 20, np.zeros(n)])
        )
        props = dict.fromkeys(policy.METHODS, prediction)
        props["joint"] = shifted
        rows = compare.budgets("toy", win, g, props)
        selected = {
            r["mask"]: r for r in rows if r["method"] == "joint" and r["rate"] == 0.2
        }
        self.assertEqual(selected["own"]["changed"], 2)
        self.assertEqual(selected["own"]["net"], 0)
        self.assertEqual(selected["history"]["changed"], 2)
        self.assertEqual(selected["history"]["net"], 1)


if __name__ == "__main__":
    unittest.main()
