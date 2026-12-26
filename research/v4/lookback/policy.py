"""Matched classifiers and a live controller with strictly earlier camera receipts."""

import numpy as np
import torch
from torch import nn

from ..twostep.live import Navigator
from ..twostep.physics import A
from ..twostep.policy import encode, rule
from ..twostep.tree import first
from ..twostep.world import SEEDS
from .records import Receipts, DEPTH, FIELDS

HEADS = ("direct", "factor")
VIEWS = ("summary", "history")


def features(x, history, view):
    if view not in VIEWS:
        raise ValueError("unknown observation view")
    if view == "summary":
        history = np.zeros((len(x), DEPTH, len(FIELDS)), "f")
    if history.shape != (len(x), DEPTH, len(FIELDS)) or not np.isfinite(history).all():
        raise ValueError("invalid receipt history")
    return np.column_stack((encode(x, 0), history.reshape(len(x), -1))).astype("f")


class Predictor(nn.Module):
    def __init__(self, mu, sd, head):
        super().__init__()
        if head not in HEADS:
            raise ValueError("unknown classifier")
        self.head = head
        self.register_buffer("mu", mu)
        self.register_buffer("sd", sd)
        self.net = nn.Sequential(
            nn.Linear(len(mu), 64),
            nn.SiLU(),
            nn.Linear(64, 48),
            nn.SiLU(),
            nn.Linear(48, A * 3 if head == "direct" else 1 + 2 * A),
        )

    def logits(self, x):
        return self.net(((x - self.mu) / self.sd).clip(-5, 5))

    def forward(self, x):
        z = self.logits(x)
        if self.head == "direct":
            # Categories: rescue, loss, equal outcome.
            return z.reshape(len(x), A, 3).softmax(-1)[:, :, :2]
        fail = z[:, :1].sigmoid()
        gate = torch.stack((fail, 1 - fail), dim=2)
        return gate * z[:, 1:].reshape(len(x), A, 2).sigmoid()


def path(output, head, view):
    return output / "models" / f"{head}_{view}.pt"


def load(output, head, view):
    record = torch.load(path(output, head, view), map_location="cpu", weights_only=True)
    if (
        record["head"] != head
        or record["view"] != view
        or len(record["states"]) != len(SEEDS)
    ):
        raise ValueError("unmatched classifier")
    models = []
    for state in record["states"]:
        model = Predictor(state["mu"], state["sd"], head)
        model.load_state_dict(state)
        models.append(model.eval())
    return tuple(models)


@torch.inference_mode()
def predict(models, x, history, view):
    # Fixed row count for every forward pass, including a single online arrival.
    data = torch.from_numpy(features(x, history, view))
    output = []
    for block in data.split(128):
        padded = nn.functional.pad(block, (0, 0, 0, 128 - len(block)))
        p = torch.stack([m(padded) for m in models]).mean(0)[: len(block)]
        output.append(p.numpy())
    result = np.concatenate(output)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite prediction")
    return result


def pick(probabilities, geometry, threshold):
    score = probabilities[:, :, 0] - probabilities[:, :, 1]
    score[np.arange(len(score)), geometry] = -np.inf
    return np.where(score.max(1) > threshold, score.argmax(1), geometry)


class Selector:
    def __init__(self, models, view, cfg, threshold):
        self.models, self.view = models, view
        self.cfg, self.threshold = cfg, threshold
        self.previous = None

    def choose(self, x, stage):
        baseline = rule(x, stage, self.cfg)
        if stage != 0:
            return baseline
        p = predict(self.models, x, self.previous, self.view)
        return pick(p, baseline, self.threshold)


class HistoryNavigator(Navigator):
    """The parent consumes the latest return. Attach three older ones at stage zero."""

    def __init__(self, n, agent):
        super().__init__(n, agent)
        self.receipts = Receipts(n)

    def step(self, obs):
        self.receipts.observe(obs)
        k = np.flatnonzero(first(obs) & (self.choice[:, 0] < 0))
        if len(k):
            self.agent.previous = self.receipts.previous(obs, k)
        return super().step(obs)
