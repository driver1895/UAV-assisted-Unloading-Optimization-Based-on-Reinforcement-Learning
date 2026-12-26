"""Only 4.9I training and validation roots are admitted for 4.9K development."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ..conditional.spec import store
from ..dynamic.train import atomic
from ..twostep.data import read
from ..twostep.policy import rule
from ..twostep.world import SEEDS
from ..uplift.develop import ROOT as J, verify, geometric_continuations
from ..window.score import write
from .collect import ROOT, read_history
from .diagnose import labels
from .evaluate import screen
from .policy import Predictor, HEADS, VIEWS, features, path, predict, load

MARGINS = (0.0, 0.02, 0.04, 0.08)


def training_loss(model, x, success, base, other):
    z = model.logits(x)
    flip = success != base[:, None]
    if model.head == "direct":
        category = torch.where(flip, base[:, None].long(), 2)
        return F.cross_entropy(z.reshape(len(x), -1, 3)[other], category[other])
    # A failed reference supervises the rescue head. A successful one
    # supervises the loss head. At inference the model predicts this split.
    conditional = z[:, 1:].reshape(len(x), -1, 2)
    channel = base.long()[:, None].expand_as(success)
    logits = conditional.gather(2, channel.unsqueeze(-1)).squeeze(-1)
    return F.binary_cross_entropy_with_logits(z[:, 0], (~base).float()) + (
        F.binary_cross_entropy_with_logits(logits[other], flip[other].float())
    )


def fit(x, win, g, head, view, output):
    inputs = torch.from_numpy(x)
    base, _, other = labels(win, g)
    targets = [torch.from_numpy(v) for v in (win, base, other)]
    mu = inputs.mean(0)
    sd = inputs.std(0, unbiased=False).clamp_min(0.03)
    states = []
    for seed in SEEDS:
        torch.manual_seed(49820 + seed)
        model = Predictor(mu, sd, head)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02)
        for epoch in range(30):
            if epoch == 22:
                optimizer.param_groups[0]["lr"] *= 0.25
            for k in torch.randperm(len(x)).split(256):
                loss = training_loss(model, inputs[k], *(y[k] for y in targets))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        states.append(model.state_dict())
    atomic(dict(head=head, view=view, states=states), path(output, head, view))


def selection(output):
    with (output / "development.csv").open(encoding="utf8", newline="") as f:
        table = list(csv.DictReader(f))
    grid = [(h, v, t) for h in HEADS for v in VIEWS for t in MARGINS]
    if [(r["head"], r["view"], float(r["threshold"])) for r in table] != grid:
        raise ValueError("incomplete development grid")
    average = {
        head: float(np.mean([float(r["brier"]) for r in table if r["head"] == head]))
        for head in HEADS
    }
    head = min(HEADS, key=average.get)
    eligible = [
        r
        for r in table
        if r["head"] == head and r["view"] == "history" and r["qualifies"] == "True"
    ]
    threshold = 0.0
    if eligible:
        winner = max(
            eligible,
            key=lambda r: (
                int(r["rescued"]) - int(r["lost"]),
                -float(r["risk"]),
                float(r["threshold"]),
            ),
        )
        threshold = float(winner["threshold"])
    return dict(
        head=head, threshold=threshold, dev_pass=bool(eligible), pooled_brier=average
    )


def development(split, cfg):
    base, tree = read(split)
    saved = read_history(split)
    np.testing.assert_array_equal(tree["row"], saved["row"])
    branches = geometric_continuations(tree, cfg)
    return base, branches, tree["row"], tree["x1"], saved["history"]


def main(output):
    torch.set_num_threads(1)
    if (output / "lock.json").exists():
        from .freeze import verify_lock

        print(verify_lock(output)["selection"])
        return
    cfg = verify(J)["cfg"]
    (output / "models").mkdir(parents=True, exist_ok=True)
    _, outcomes, _, train_x, train_history = development("train", cfg)
    win = outcomes["status"] == 1
    geometry = rule(train_x, 0, cfg)
    base, branches, row, x, hist = development("valid", cfg)
    g = rule(x, 0, cfg)
    rows = []
    for head in HEADS:
        for view in VIEWS:
            train = features(train_x, train_history, view)
            fit(train, win, geometry, head, view, output)
            probs = predict(load(output, head, view), x, hist, view)
            tested = screen(base, branches, row, g, probs, MARGINS)
            rows.extend(dict(head=head, view=view, **r) for r in tested)
            print(head, view, "brier", tested[0]["brier"], flush=True)
    write("development.csv", rows, output)
    choice = selection(output)
    store(output / "selection.json", choice)
    print(choice, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT)
    main(parser.parse_args().output)
