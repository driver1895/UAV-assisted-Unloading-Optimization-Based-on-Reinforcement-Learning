"""A root decision scores paired rescues and losses against geometry."""

import numpy as np
import torch
from torch import nn

from ..twostep.physics import A
from ..twostep.policy import encode, rule
from ..twostep.world import SEEDS

LOSS, SAME, RESCUE = range(3)


class PairedHead(nn.Module):
    def __init__(self, mu, sd):
        super().__init__()
        self.register_buffer("mu", mu)
        self.register_buffer("sd", sd)
        self.net = nn.Sequential(
            nn.Linear(len(mu), 64),
            nn.SiLU(),
            nn.Linear(64, 48),
            nn.SiLU(),
            nn.Linear(48, A * 3),
        )

    def forward(self, x):
        x = ((x - self.mu) / self.sd).clip(-5.0, 5.0)
        return self.net(x).reshape(len(x), A, 3)


def model_path(output, seed):
    return output / "models" / f"paired_{seed}.pt"


def load_models(output):
    models = []
    for seed in SEEDS:
        state = torch.load(
            model_path(output, seed), weights_only=True, map_location="cpu"
        )
        model = PairedHead(state["mu"], state["sd"])
        model.load_state_dict(state)
        models.append(model.eval())
    return tuple(models)


class GeometryFallback:
    def __init__(self, cfg, models, threshold):
        self.cfg = cfg
        self.models = models
        self.threshold = threshold

    @torch.inference_mode()
    def propose(self, x):
        baseline = rule(x, 0, self.cfg)
        inputs = torch.from_numpy(encode(x, 0))
        mean = torch.stack([m(inputs).softmax(-1) for m in self.models]).mean(0)
        score = (mean[:, :, RESCUE] - 2.0 * mean[:, :, LOSS]).numpy()
        if not np.isfinite(score).all():
            raise ValueError("nonfinite action score")
        rows = np.arange(len(x))
        score[rows, baseline] = -np.inf
        candidate = score.argmax(1)
        return baseline, candidate, score[rows, candidate]

    def choose(self, x, stage):
        if stage or not len(x):
            return rule(x, stage, self.cfg)
        baseline, candidate, score = self.propose(x)
        return np.where(score > self.threshold, candidate, baseline)
