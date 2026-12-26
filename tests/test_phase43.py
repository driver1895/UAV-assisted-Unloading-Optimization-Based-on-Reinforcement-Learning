import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

from research.v4.dynamic import backend
from research.v4.dynamic.scene import (
    Case,
    cases,
    generate,
    boxes,
    sweep,
    static_world,
    CFG,
    STRIDE,
    NAMES,
)
from research.v4.dynamic.env import Fleet, BODY
from research.v4.dynamic.spatial import voxelize
from research.v4.dynamic.control import rules
from research.v4.dynamic.policy import features, Navigator, Pilot, load_model
from research.v4.dynamic.vision import detect
from research.v4.dynamic.learning import collect, ppo, returns
from research.v4.dynamic.train import run
from research.v4.dynamic.evaluate import shuffle_plans
from research.v4.dynamic.intervene import anchors, branch
from research.v4.dynamic.statistics import boot
from research.v4.dynamic.study import ROOT, suite

JOB = Case(2150, "sway", 100)
NATIVE = backend.native() is not None


class MovingWorldTests(unittest.TestCase):
    def test_sweep_moving_into_hover(self):
        f, c, _ = generate(JOB)
        t = c[0].copy()
        p = np.r_[f[0, 0], t[0]]
        next_t = t.copy()
        next_t[0, 1] += 1.0
        dt, event = sweep(p, p, 0.23, f, t, next_t)
        self.assertEqual(event, "collision")
        self.assertAlmostEqual(dt, f[0, 3] - 0.23)
        self.assertIsNone(sweep(p, p, 0.23, f, t, t)[1])
        if NATIVE:
            q, ticks, status = backend.initial(1)
            q[0, :3] = p
            trajectory = np.stack([t] + [next_t] * 10)[None]
            backend.advance(
                q, ticks, status, np.zeros((1, 4)), f[None], trajectory, "native"
            )
            self.assertEqual(status[0], 2)
            self.assertEqual(ticks[0], 1)

    def test_no_tunnel_and_boundary(self):
        f, c, _ = generate(JOB)
        t = c[0]
        p = np.r_[f[0, 0] - 2, t[0, 0], 0.4]
        dt, result = sweep(p, p + [5.0, 0.0, 0.0], 0.23, f, t, t)
        self.assertEqual(result, "collision")
        self.assertAlmostEqual(dt, (2 - 0.23) / 5)
        q = np.array([1.0, 2.0, 1.0])
        self.assertEqual(sweep(q, q + [0, 0, -2], 0.23, f, t, t)[1], "boundary")

    def test_common_random_numbers(self):
        f, c, s = generate(Case(123, "lift", 200, 8, 75))
        self.assertGreater(len(np.unique(s)), 2)
        for m in NAMES:
            g, a, b = generate(Case(123, m, 200, 12, 75))
            np.testing.assert_array_equal(f, g)
            np.testing.assert_allclose(c[0], a[0])
            np.testing.assert_array_equal(s, b)
            static_world(f, a[0]).validate(CFG.radius)
        self.assertTrue((c[:, :, 0] == c[0, :, 0]).all())

    def test_empty_ray_and_no_free_behind_hit(self):
        d = np.array([[[1.0, 0.0, 0.0]]])
        volume = voxelize(d, np.array([[6.0]]), np.array([[False]]))
        self.assertEqual(volume[0, 1].sum(), 6)
        self.assertEqual(volume[0, 0].sum(), 0)
        volume = voxelize(d, np.array([[2.6]]), np.array([[True]]))
        self.assertEqual(volume[0, 1].sum(), 2)
        self.assertEqual(volume[0, 0, 2].sum(), 1)
        self.assertFalse((volume[:, 0] & volume[:, 1]).any())

    def test_exposure_pose_and_mask(self):
        e = Fleet([Case(2213, "sway", 300)] * 2, spatial=True)
        e.pose[:, 0] = 3.1
        cmd = np.tile([1.0, 0.0, 0.4], (2, 1))
        off = np.full(2, -1)
        e.step(cmd, off)
        shot, _ = e.step(cmd, off, mask=np.array([False, True]))
        self.assertTrue(shot.all())
        before = e.pending_end.copy()
        self.assertEqual(e.observe().volume.shape[0], 0)
        self.assertFalse(e.track.count.any())
        p = e.pending_pose.copy()
        dirs = np.ascontiguousarray(
            BODY @ p[:, 6:15].reshape(-1, 3, 3).transpose(0, 2, 1)
        )
        a, b = backend.render(
            p[:, :3].copy(), dirs, boxes(e.frame, e.path[:, 10]), "python"
        )
        np.testing.assert_allclose(a, before, atol=1.0e-10)
        expected = detect(p[:, :3], dirs, a, b)
        for _ in range(5):
            self.assertFalse(e.observe().eligible.any())
            e.step(cmd, off)
        self.assertTrue((e.completed == 1).all())
        self.assertTrue((e.work == 60).all())
        self.assertAlmostEqual(e.observe().age[0], 0.3)
        self.assertEqual(e.observe().age[1], -1.0)
        self.assertEqual(len(e.observe().volume), 1)
        self.assertTrue((expected.edges[0] > 0).all())
        np.testing.assert_allclose(e.track.pos[0], expected.center[0])
        self.assertFalse(e.track.count[1].any())
        self.assertTrue((e.track.when[0] == 10).all())

    def test_exact_service_boundary_and_terminal_truncation(self):
        e = Fleet([Case(315, "lift", 150, budget=2)])
        cmd = np.zeros((1, 3))
        for _ in range(4):
            e.step(cmd, np.array([-1]))
        self.assertTrue(e.observe().eligible[0])
        e.step(cmd, np.array([0]))
        self.assertEqual(e.spent[0], 2)
        self.assertEqual(e.capture[0], 40)
        e.pose[0, 2] = 0.231
        e.pose[0, 5] = -1.0
        e.step(cmd, np.array([-1]))
        self.assertEqual(e.status[0], 3)
        self.assertEqual(e.work[0], 41)
        self.assertEqual(e.completed[0], 1)
        with self.assertRaises(RuntimeError):
            e.step(cmd, np.array([-1]))

    def test_overspend_cancel_and_causal_inputs(self):
        e = Fleet([JOB])
        with self.assertRaises(ValueError):
            e.step(np.zeros((1, 3)), np.zeros(1, int))
        q = e.take([0, 0])
        q.service[0] += 10
        q.path[0, 100:] += 0.1
        before = features(q.observe())
        np.testing.assert_array_equal(before[0], before[1])
        q.step(np.zeros((2, 3)), np.full(2, -1))
        q.step(np.zeros((2, 3)), np.full(2, -1))
        self.assertNotEqual(q.pending[0], q.pending[1])
        now = features(q.observe())
        np.testing.assert_array_equal(now[0], now[1])
        for _ in range(2):
            q.step(np.zeros((2, 3)), np.full(2, -1))
        q.pose[:, 18] = 0.25
        for _ in range(5):
            q.pose[:, 19] = 0.5
            q.step(np.zeros((2, 3)), rules(q.observe(), "wait0"))
        self.assertTrue((q.expired == 1).all())
        self.assertTrue((q.spent == 1).all())
        self.assertFalse(e.spent.any())

    def test_reset_isolation(self):
        e = Fleet([JOB, JOB], spatial=True)
        for _ in range(4):
            e.step(np.zeros((2, 3)), rules(e.observe(), "track"))
        snap = e.take([1])
        e.reset([0], [Case(120, "lift", 300)])
        for name, value in vars(snap).items():
            if isinstance(value, np.ndarray):
                np.testing.assert_array_equal(value[0], getattr(e, name)[1])
        self.assertEqual(e.ticks[0], 0)
        self.assertEqual(e.last[0], -1)
        self.assertFalse(e.voxels[0].any())
        self.assertFalse(e.track.count[0].any())
        self.assertEqual(e.cases[1], JOB)
        with self.assertRaises(ValueError):
            e.reset([1, 1], [JOB, JOB])

    @unittest.skipUnless(NATIVE, "Build the optional CPU kernel to compare with Python")
    def test_native_interop(self):
        f, c, _ = generate(JOB)
        a, t, s = backend.initial(1)
        b, u, v = backend.initial(1)
        for i in range(30):
            path = c[i * STRIDE : i * STRIDE + STRIDE + 1][None]
            command = np.array([[2.0, 0.2, -0.5, 0.3]])
            backend.advance(a, t, s, command, f[None], path, "native")
            backend.advance(b, u, v, command, f[None], path, "python")
            np.testing.assert_allclose(a, b, atol=1e-10)
        directions = np.ascontiguousarray(
            BODY @ a[:, 6:15].reshape(1, 3, 3).transpose(0, 2, 1)
        )
        args = (a[:, :3].copy(), directions, boxes(f[None], c[300][None]))
        end, hit = backend.render(*args, "native")
        d, h = backend.render(*args, "python")
        np.testing.assert_allclose(end, d, atol=1e-10)
        np.testing.assert_array_equal(hit, h)


class LearningTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(43000)

    def test_semimarkov(self):
        rewards = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]]).T
        live = np.ones_like(rewards, bool)
        event = np.array([0, 1, 0, 0, 1], bool)[:, None]
        v = np.ones((5, 1, 2))
        v[4, 0, 1] = 7.0
        result = returns(rewards, live, event, v, lam=0, gamma=0.5)
        self.assertAlmostEqual(result[1, 0, 1], 2 + 1.5 + 1 + 0.125 * 7)
        self.assertAlmostEqual(result[4, 0, 1], 5)
        result = returns(rewards, live, event, v, lam=1, gamma=1)
        np.testing.assert_allclose(result[:, 0, 1], [0, 14, 0, 0, 5])
        np.testing.assert_allclose(result[:, 0, 0], [15, 14, 12, 9, 5])

    def test_delivery_only_encoder(self):
        model = Navigator()
        e = Fleet([JOB], spatial=True)
        p = Pilot(model)
        with patch.object(model.encoder, "forward", wraps=model.encoder.forward) as f:
            for _ in range(4):
                action = p.decide(e.observe())
                e.step(action.cmd, action.slots)
            self.assertEqual(f.call_count, 1)
        h = p.hidden.clone()
        q = p.take([0])
        q.decide(e.observe())
        self.assertTrue(torch.equal(p.hidden, h))

    def test_training_heads(self):
        model = Navigator()
        b, summary = collect([JOB, Case(401, "lift", 300)], model, seed=44)
        opt = torch.optim.Adam(model.parameters(), lr=0.0002)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        results = ppo(model, opt, b)
        self.assertEqual(int((b.slot >= 0).sum()), summary["events"])
        self.assertLess(results["parity"], 0.001)
        for k in (
            "fast.2.weight",
            "scheduler.2.weight",
            "encoder.0.weight",
            "memory.weight_hh_l0",
        ):
            self.assertFalse(torch.equal(before[k], model.state_dict()[k]))

    def test_shuffled_and_holdouts(self):
        cs = suite("main")
        self.assertEqual(len(set(c.uid for c in cs)), 768)
        self.assertFalse({c.seed for c in cs} & {c.seed for c in suite("tune")})
        source = np.array([[1, 2, 5, -1]] * len(cs))
        result, donors = shuffle_plans(cs, source, 0)
        for i, j in enumerate(donors):
            self.assertNotEqual(cs[i].seed, cs[j].seed)
            self.assertEqual(
                (cs[i].budget, cs[i].family, cs[i].delay),
                (cs[j].budget, cs[j].family, cs[j].delay),
            )
        np.testing.assert_array_equal(result[:, 3], np.ones(len(cs)))
        np.testing.assert_allclose(
            boot(np.zeros((5, 10, 3)), np.arange(10), draws=20), 0.0
        )

    @unittest.skipUnless(
        NATIVE, "long deterministic resume test needs CPU acceleration"
    )
    def test_resume(self):
        with tempfile.TemporaryDirectory() as parent:
            a = Path(parent) / "a"
            b = Path(parent) / "b"
            opts = dict(n=3, warm=1, bc_epochs=1, validate_every=0)
            direct = run(a, updates=2, **opts)
            run(b, updates=1, **opts)
            run(b, updates=2, resume=True, **opts)
            loaded = load_model(b / "policy.pt")
            for p, q in zip(direct.parameters(), loaded.parameters()):
                self.assertTrue(torch.equal(p, q))

    @unittest.skipUnless(NATIVE, "batched counterfactual test needs CPU acceleration")
    def test_intervention(self):
        model = load_model(ROOT / "models/joint/s0/policy.pt")
        snap, p, indices = anchors(cases(15001, 2, ("sway",)), model, "native")
        self.assertEqual(len(indices), 4)
        ticks = snap.ticks.copy()
        blind = branch(snap, p, "blind")
        self.assertEqual(len(blind), 16)
        self.assertTrue(all(r["first_change"] is None for r in blind))
        for index, r in enumerate(blind):
            self.assertIn(r["window_tick"], [-1, 80 * (index % 2)])
        np.testing.assert_array_equal(snap.ticks, ticks)
