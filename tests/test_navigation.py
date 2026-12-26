import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from aeronav.branches import probe
from aeronav.config import Config
from aeronav.env.sensors import Camera, Frame, FrameQueue
from aeronav.env.sim import Sim
from aeronav.env.world import SCENES, warehouse
from aeronav.evaluate import evaluate, schedule
from aeronav.policies.geometric import Geometric
from aeronav.report import report


class Geometry(unittest.TestCase):
    def setUp(self):
        self.w = replace(warehouse("aisle", 0, 0.23), boxes=np.empty((0, 2, 3)))

    def test_geometry_validation(self):
        for kwargs in [
            dict(physics_hz=250),
            dict(delay_ms=-1),
            dict(near=11),
            dict(tau=0.001),
            dict(radius=float("nan")),
            dict(width=True),
        ]:
            with self.assertRaises(ValueError):
                Config(**kwargs)
        for name in SCENES:
            for seed in range(15):
                warehouse(name, seed, 0.23).validate(0.23)

    def test_swept_collision_and_tangent(self):
        w = replace(self.w, boxes=np.array([[[2, 3, 0], [2.001, 6, 4]]]))
        a, b = np.array([1.0, 2.75, 2.0]), np.array([4.0, 2.75, 2.0])
        self.assertEqual(w.sweep(a, b, 0.25), (0.25, "collision"))
        self.assertEqual(w.sweep(a, a, 0.25), (1.0, None))
        self.assertEqual(w.sweep(a, a - 1, 0.25), (0.75, "boundary"))
        with self.assertRaises(ValueError):
            w.validate(0.25)

    def test_projection_translation_and_yaw(self):
        cam = Camera(Config())
        for x, yaw, expected in [(21, 0, 3), (22, 0, 2), (21, np.pi / 2, 5)]:
            d, v = cam.render(self.w, np.array([x, 5.0, 2.0]), yaw)
            self.assertTrue(v[30, 40])
            self.assertAlmostEqual(d[30, 40], expected)
        d, v = cam.render(self.w, np.array([1.0, 5.0, 2.0]), 0)
        self.assertFalse(v[30, 40])
        self.assertEqual(d[30, 40], 10)
        self.assertAlmostEqual(d[0, 40], 2 / cam.up[0], places=5)
        self.assertAlmostEqual(d[30, 0], 5 / cam.left[0], places=5)


class Dynamics(unittest.TestCase):
    def setUp(self):
        self.s = Sim()
        self.s.reset("aisle")

    def test_hover_braking_and_limits(self):
        s = self.s
        s.step(np.zeros(4))
        np.testing.assert_array_equal(s.pos, s.world.start)
        s.step([3, 4, 0, 10])
        self.assertEqual(len(s.physics_log), 10)
        self.assertAlmostEqual(np.linalg.norm(s.previous[:3]), 2)
        self.assertAlmostEqual(s.yaw, 0.075)
        self.assertLessEqual(np.linalg.norm(s.vel), 0.15 + 1e-9)
        s.reset("aisle")
        for _ in range(30):
            s.step([2, 0, 0, 0])
        self.assertGreater(s.vel[0], 1.98)
        v = s.vel[0]
        s.step([0] * 4)
        self.assertAlmostEqual(v - s.vel[0], 0.15)

    def test_turn_radius(self):
        s = self.s
        for _ in range(20):
            s.step([1, 0, 0, 0])
        # Once tracking stabilizes, radius is tangential speed / angular speed.
        for _ in range(30):
            s.step([1, 0, 0, 0.6])
        p = s.pos.copy()
        v = np.linalg.norm(s.vel)
        for _ in range(10):
            s.step([1, 0, 0, 0.6])
        self.assertAlmostEqual(
            np.linalg.norm(s.pos - p) / (2 * np.sin(0.15)), v / 0.6, delta=0.01
        )

    def test_terminal_conditions(self):
        s = self.s
        with self.assertRaises(ValueError):
            s.step([1, 2, np.nan, 4])
        s.pos = s.world.goal.copy()
        for _ in range(9):
            self.assertFalse(s.step([0] * 4)[2])
        self.assertEqual(s.step([0] * 4)[3]["outcome"], "success")
        with self.assertRaises(RuntimeError):
            s.step([0] * 4)
        s.reset()
        s.deadline = 4
        self.assertEqual(s.step([0] * 4)[3]["outcome"], "timeout")
        self.assertEqual(s.tick, 4)
        s.reset()
        s.pos[0] = 0.231
        s.vel[0] = -2
        self.assertEqual(s.step([-2, 0, 0, 0])[3]["outcome"], "boundary")
        self.assertAlmostEqual(s.pos[0], 0.23)
        s.reset("aisle")
        s.pos[:] = [2.769, 2, 2]
        s.vel[0] = 2
        self.assertEqual(s.step([2, 0, 0, 0])[3]["outcome"], "collision")


class Timing(unittest.TestCase):
    def test_out_of_order_duplicate_blackout(self):
        q = FrameQueue()

        def frame(i, t):
            return Frame(i, i * 10, t, None, None, None)

        q.pending.extend([frame(0, 35), frame(1, 15), frame(2, 24)])
        self.assertTrue(q.receive(25))
        self.assertEqual(q.latest.number, 2)
        q.pending.append(frame(2, 30))
        self.assertFalse(q.receive(35))
        q.pending.append(frame(3, 40))
        self.assertFalse(q.receive(40, True))
        self.assertFalse(q.receive(41))
        self.assertEqual(q.discarded, 4)

    def test_cold_start_delay_and_reset(self):
        s = Sim()
        o = s.reset(drops=[2, 3])
        self.assertFalse(o.valid.any())
        self.assertEqual(o.age, -1)
        data = [s.step([1, 0, 0, 0])[0] for _ in range(4)]
        self.assertEqual([o.age for o in data], [0.05, 0.10, 0.15, 0.05])
        self.assertEqual([o.fresh for o in data], [True, False, False, True])
        np.testing.assert_array_equal(data[0].depth, data[2].depth)
        self.assertGreater(data[2].displacement[0], data[0].displacement[0])
        self.assertEqual(s.reset().age, -1)
        self.assertIsNone(s.queue.latest)

    def test_fork_rng_and_no_future_leak(self):
        s = Sim(Config(jitter_ms=90, odom_noise=0.03))
        s.reset()
        a, b = s.fork(), s.fork(4)
        for env in [a, b]:
            np.testing.assert_equal(env.obs.goal, s.obs.goal)
            self.assertFalse(hasattr(env.obs, "drops"))
        for _ in range(12):
            for env in s, a, b:
                env.step([1, 0, 0, 0.5])
            np.testing.assert_array_equal(a.obs.depth, s.obs.depth)
            np.testing.assert_array_equal(s.obs.goal, b.obs.goal)
            self.assertEqual(a.obs.age, s.obs.age)

    def test_four_branch_replay(self):
        s = Sim()
        s.reset("shelves", 1)
        p = Geometric(s.cfg)
        for _ in range(25):
            s.step(p.act(s.obs))
        calls = p.calls
        out = probe(s, p, missed=0)
        self.assertEqual(out["N1"], out["B1"])
        self.assertEqual(out["N2"], out["B2"])
        out = probe(s, p, missed=8)
        self.assertEqual(out["N1"]["trace"][0], out["B1"]["trace"][0])
        self.assertEqual(out["B1"]["trace"][8]["age"], 0.45)
        self.assertEqual(out["B1"]["trace"][9]["age"], 0.05)
        self.assertEqual((s.tick, p.calls), (250, calls))

    def test_matched_fault_budget(self):
        for n in [0, 99, 100, 211, 300]:
            for mode in ["shuffle", "burst"]:
                slots = schedule(mode, 123, n)
                self.assertEqual(len(set(slots)), 8 * (n // 100))
                self.assertTrue(all(0 < i <= n for i in slots))
                if mode == "burst" and slots:
                    self.assertEqual(slots[7] - slots[0], 7)

    def test_end_to_end(self):
        with TemporaryDirectory() as folder:
            root = Path(folder) / "eval"
            evaluate(Config(), SCENES, ["normal"], [0], root)
            result = json.loads((root / "summary.json").read_text())
            self.assertEqual(result["counts"], dict(success=3))
            self.assertEqual(len(list(root.glob("*.csv"))), 3)
            self.assertIn("shelves-0-normal", report(root).read_text(encoding="utf8"))
            with self.assertRaises(FileExistsError):
                evaluate(Config(), SCENES, ["normal"], [0], root)
