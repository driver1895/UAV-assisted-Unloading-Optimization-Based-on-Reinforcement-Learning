import argparse
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from aeronav.config import Config

if find_spec("torch"):
    import torch
    from aeronav.ppo import ActorCritic, gae, train_ppo, rollout


@unittest.skipUnless(find_spec("torch"), "Requires optional train dependencies")
class RecurrentPPO(unittest.TestCase):
    def test_gae(self):
        np.testing.assert_allclose(
            gae([1, 2, 3], [False, True, False], [1, 2, 3, 4], 1, 1), [2, 0, 4]
        )

    def test_recurrent_replay(self):
        torch.set_num_threads(1)
        model = ActorCritic()
        batch, _ = rollout(model, Config(), torch.device("cpu"), 123, 16)
        images, states, raw, logp, _, _, starts = batch
        dist, _, _ = model(images, states, starts=starts)
        torch.testing.assert_close(dist.log_prob(raw).sum(-1), logp)
        _, v, _ = model(images, states, starts=(0, 8))
        _, fresh, _ = model(images[8:], states[8:])
        torch.testing.assert_close(v[8:], fresh)

    def test_resume(self):
        with TemporaryDirectory() as folder:

            def run(key, updates, resume=None):
                path = Path(folder) / key
                args = argparse.Namespace(
                    steps=12,
                    updates=updates,
                    seed=42,
                    device="cpu",
                    output=str(path),
                    resume=resume,
                )
                train_ppo(Config(), args)
                return str(path / "checkpoint.pt")

            split = run("part2", 1, run("part1", 1))
            full = run("full", 2)
            first, second = [
                torch.load(f, weights_only=True, map_location="cpu")
                for f in [split, full]
            ]
            torch.testing.assert_close(first["model"], second["model"], atol=0, rtol=0)
            torch.testing.assert_close(first["optim"], second["optim"], atol=0, rtol=0)
