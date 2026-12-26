"""Two-shot causal deployment, numerical physics parity and independent statistical checks."""

import unittest
import numpy as np
import torch
from research.v4.twostep import (
    world,
    metrics,
    live,
    tree,
    physics,
    train,
    execute,
)
from research.v4.twostep.data import read
from research.v4.twostep.freeze import freeze
from research.v4.twostep.study import ceiling
from research.v4.timing.experiment import capture
from research.v4.timing.kernel import Scene
from research.v4.timing.control import geometry
from research.v4.conditional.cost import risk, severity


class Invariants(unittest.TestCase):
    def test_fresh_ids_and_matched_transfer(self):
        seen = set()
        for name in world.SPLITS:
            s = world.design(name)
            self.assertFalse(seen.intersection(s["keys"]))
            self.assertGreater(s["keys"].min(), 50000000)
            seen.update(s["keys"])
            np.testing.assert_array_equal(np.unique(s["codes"]), np.arange(4))
        a, b = world.design("test"), world.design("six")
        for name in a:
            if name != "budget":
                np.testing.assert_array_equal(a[name], b[name])
        self.assertTrue((a["budget"] == 8).all() and (b["budget"] == 6).all())

    def test_crossfit_root_is_excluded_from_both_heads(self):
        for seed in world.SEEDS:
            roots = []
            for a, b, c in train.folds(201, seed):
                self.assertEqual(len(set(a.tolist()) & set(b.tolist())), 0)
                self.assertTrue(set(c.tolist()).isdisjoint([*a.tolist(), *b.tolist()]))
                roots.extend(c.tolist())
            self.assertEqual(sorted(roots), list(range(201)))

    def test_fractional_tail_including_rare_outside_band(self):
        rng = np.random.default_rng(15)
        for n in (7, 191, 1000):
            cost = rng.integers(20, size=n) / 16
            t = metrics.Tail(cost)
            draws = rng.multinomial(n, np.full(n, 1 / n), size=41)
            for i, k in enumerate([t.order[0], t.order[-1]]):
                draws[i] = 0
                draws[i, k] = n
            fast = t.evaluate(draws, draws @ t.pre, draws @ t.sum)
            ref = []
            for draw in draws:
                y = np.sort(np.repeat(cost, draw))[::-1]
                k = n // 5
                ref.append((sum(y[:k]) + y[k] * (n / 5 - k)) / (n / 5))
            np.testing.assert_allclose(fast, ref, atol=1e-12, rtol=0)


class FlightStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.cfg = freeze()
        cls.b, cls.a = read("probe")
        cls.s = world.design("probe")

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_uniform_gain_matches_old_native_kernel(self):
        _, k, snap = tree.prefix(world.environment(world.part(self.s, slice(0, 48))))
        _, prior = tree.start(snap)
        r, f, _, _, _ = tree.transition(snap, prior, np.arange(len(k)) % 9)
        self.assertGreater(len(r), 0)
        x, z = tree.entry(f)
        record = capture(f, z)
        e = f.e
        result = physics.integrate(e, z, record["post"])
        original = Scene(e.pose, e.ticks, z, record["post"], e.frame, e.path)
        for i in (0, 4, 8):
            old = original.simulate(
                np.arange(e.n)[:, None], np.arange(6), physics.AXES[i, 0]
            )
            np.testing.assert_allclose(
                result[:, :, i], old[:, :, [0, 1, 2, 7]], rtol=0, atol=1e-10
            )
        bad = record["post"].copy()
        bad[0, 0, 0] = e.ticks[0] + 1
        with self.assertRaises(ValueError):
            physics.integrate(e, z, bad)

    def test_causality_before_next_observation(self):
        arm = "cf"
        v, j, t = execute.act(self.b, self.a, arm, 1, self.cfg)
        altered = {
            **self.a,
            "x3": np.zeros_like(self.a["x3"]),
            "speed": np.zeros_like(self.a["speed"]),
        }
        _, j2, _ = execute.act(self.b, altered, arm, 1, self.cfg)
        np.testing.assert_array_equal(j[:, :2], j2[:, :2])
        altered["x2"] = np.zeros_like(self.a["x2"])
        _, j3, _ = execute.act(self.b, altered, arm, 1, self.cfg)
        np.testing.assert_array_equal(j[:, 0], j3[:, 0])
        self.assertTrue(np.all((t >= 0) == (j >= 0)))
        np.testing.assert_array_equal(
            v["status"][np.setdiff1d(np.arange(len(v["status"])), self.a["row"])],
            self.b["status"][np.setdiff1d(np.arange(len(v["status"])), self.a["row"])],
        )

    def test_missing_nodes_are_not_extra_examples(self):
        a = self.a
        blank = a["t2"] < 0
        self.assertTrue(blank.any())
        self.assertTrue((a["use"][blank] < 0).all())
        for key in ("status", "speed", "ticks", "passed"):
            z = a[key][blank]
            self.assertTrue((z == z[:, :1, :1]).all())
        x, mask, _ = train.tensors(a)
        np.testing.assert_array_equal(mask[1].numpy(), ~blank)
        np.testing.assert_array_equal(mask[2].numpy(), a["use"] >= 0)
        self.assertEqual(x[0].shape[0], len(a["row"]))

    def test_ablations_route_the_right_actions(self):
        def get(arm):
            return execute.act(self.b, self.a, arm, 0, self.cfg)[1]

        g, j, s, m = map(get, ("geometry", "cf", "sense", "motion"))
        np.testing.assert_array_equal(s[:, 0] // 3, j[:, 0] // 3)
        np.testing.assert_array_equal(s[:, 0] % 3, g[:, 0] % 3)
        np.testing.assert_array_equal(m[:, 0] // 3, g[:, 0] // 3)
        np.testing.assert_array_equal(m[:, 0] % 3, j[:, 0] % 3)
        self.assertTrue((get("no_speed")[:, 0] % 3 == 1).all())
        np.testing.assert_array_equal(get("no_gain")[:, :2], j[:, :2])
        opt = ceiling(self.a, g, self.cfg)
        self.assertTrue(np.all(opt["requires_both"] <= opt["all"]))
        self.assertFalse(
            np.any(opt["requires_both"] & (opt["motion"] | opt["two_slots"]))
        )

    def test_direct_from_launch(self):
        n = 64
        a = world.part(self.a, self.a["row"] < n)
        b = world.part(self.b, slice(n))
        e = world.environment(world.part(self.s, slice(n)))
        for arm in ("cf", "ppo", "geometry"):
            v, j, t = execute.act(b, a, arm, 2, self.cfg)
            y, p = live.fly(e.take(np.arange(n)), arm, 2, self.cfg)
            np.testing.assert_array_equal(p.choice[a["row"]], j)
            np.testing.assert_array_equal(p.times[a["row"]], t)
            for k in v:
                np.testing.assert_allclose(y[k], v[k], atol=1e-10, rtol=0)

    def test_summary_and_paired_tail(self):
        outcomes = [
            execute.act(self.b, self.a, "cf", s, self.cfg)[0] for s in world.SEEDS
        ]
        point, _ = metrics.aggregate(
            {"u": outcomes, "u2": outcomes, "v": [self.b]}, draws=81, width=20
        )
        np.testing.assert_array_equal(point["u"], point["u2"])
        ref = np.mean([risk(severity(y["status"], y["speed"])) for y in outcomes])
        self.assertAlmostEqual(point["u"][0, -1], ref, places=12)
        self.assertAlmostEqual(point["v"][0, 0], (self.b["status"] == 1).mean())

    def test_matched_validation_selection(self):
        a = self.a
        self.assertEqual(geometry(a["x1"], 2.4, 0.5).shape, (len(a["row"]),))
        from research.v4.twostep.geometry import sweep

        _, valid = read("valid")
        self.assertEqual(sweep(valid)[1], self.cfg)


if __name__ == "__main__":
    unittest.main()
