"""Online option selector. No access to ground truth or other aircraft outcomes."""

import numpy as np
import torch
from .policy import Policy, restore
from .preview import encode
from .spec import SEEDS
from .options import Controller


class Team(Policy):
    def __init__(self):
        self.models = [restore("joint", s) for s in SEEDS]
        groups = [sum([list(h[g]) for h in self.models], []) for g in (0, 1)]
        super().__init__("joint", 0, groups)


class Pilot:
    """One instance per flight or independent flight batch. Scores are passive."""

    def __init__(self, n, team=None):
        self.team = team if team is not None else Team()
        self.ctrl = Controller(n, self.choose)
        self.risk = np.full((n, 2), 0.5)
        self.spread = np.zeros((n, 2))
        self.gap = np.zeros((n, 2))

    @torch.no_grad()
    def choose(self, g, x, idx):
        actions = []
        for i in range(0, len(idx), 256):
            rows = torch.from_numpy(encode(x[i : i + 256], "joint"))
            k = idx[i : i + 256]
            padded = torch.nn.functional.pad(rows, (0, 0, 0, 256 - len(rows)))
            out = [h(padded) for h in self.team.heads[g]]
            q = torch.stack([v[0] for v in out]).mean(0)[: len(k)].numpy()
            p = torch.stack([torch.sigmoid(v[1]) for v in out])
            act = q.argmax(1)
            y = np.arange(len(k)), act
            self.risk[k, g] = p.mean(0).numpy()[y]
            spread = p.reshape(len(SEEDS), -1, 256, 9).mean(1).numpy()
            self.spread[k, g] = spread[:, y[0], y[1]].std(axis=0)
            order = np.sort(q, axis=1)
            self.gap[k, g] = order[:, -1] - order[:, -2]
            actions.append(act)
        return np.concatenate(actions)

    def step(self, o):
        return self.ctrl.step(o)
