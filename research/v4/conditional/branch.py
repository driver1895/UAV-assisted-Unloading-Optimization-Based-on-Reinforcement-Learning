"""Detached snapshots at each lane's own decision time. Branches share no mutable state."""

from copy import copy
import numpy as np
import torch
from ..dynamic.inputs import H
from ..dynamic.options import delivered
from ..braking.safety import terminal
from ..window.collect import labels
from .pilot import Pilot
from .world import episode
from .gates import GateLayer, event, fixed, COUNT


class Branch:
    def __init__(self, e, net):
        self.e = e
        self.ep = episode(e)
        self.agent = Pilot(net)
        self.agent.hidden = torch.zeros(1, e.n, H)
        self.layer = GateLayer(e.n, fixed(0, 0))

    def objects(self):
        return (
            self.e,
            self.e.track,
            self.ep.history,
            self.ep.state,
            self.layer,
            self.layer.memory,
        )

    def take(self, idx=None):
        if idx is None:
            idx = np.arange(self.e.n)
        child = copy(self)
        child.e = self.e.take(idx)
        child.ep = episode(child.e)
        child.ep.code = self.ep.code[idx].copy()
        child.agent = self.agent.take(idx)
        child.layer = GateLayer(len(idx), self.layer.policy)
        for src, dst in zip(self.objects()[2:], child.objects()[2:]):
            for key, v in vars(src).items():
                if isinstance(v, np.ndarray):
                    setattr(dst, key, v[idx].copy())
        return child

    def store(self, parent, k):
        # The inherited worlds, distortion stream and wait tape are immutable.
        # Store everything else including undelivered exposures and recurrent state.
        for dst, src in zip(self.objects(), parent.objects()):
            for key, v in vars(src).items():
                if isinstance(v, np.ndarray) and key not in (
                    "frame",
                    "path",
                    "service",
                ):
                    getattr(dst, key)[k] = v[k]
        self.agent.hidden[:, k] = parent.agent.hidden[:, k]
        self.ep.code[k] = parent.ep.code[k]

    def step(self):
        o = self.ep.observe()
        slots = self.ep.slots(o)
        u, _ = self.agent.step(o, slots)
        self.e.step(self.layer.step(o, delivered(self.e), u), slots)

    def until(self, slot):
        """Snapshot before the gated observation has updated any public memory."""
        out = self.take()
        saved = np.zeros(self.e.n, bool)
        while (self.e.status == 0).any():
            # event uses range and ordinal only. No arrival or true position.
            k = np.flatnonzero(
                event(self.e.observe(), self.layer.tick)[:, slot:].any(1)
            )
            if len(k):
                out.store(self, k)
                saved[k] = True
                # Retire these rows in the disposable parent. The child
                # preserves the exact pre-step observation and queue.
                self.e.status[k] = 4
                self.e.fresh[k] = False
                if not (self.e.status == 0).any():
                    break
            self.step()
        out.store(self, np.flatnonzero(~saved))
        np.testing.assert_array_equal(out.e.status == 0, saved)
        return out

    def finish(self):
        while (self.e.status == 0).any():
            self.step()
        gate = self.layer
        y = labels(self.e, gate.plane, gate.position, gate.tick)
        return dict(
            **terminal(self.e),
            target=y["target"],
            match=y["match"],
            wrong=y["wrong"],
            tick=gate.tick,
            state=gate.state,
        )


def tree(e, net):
    """Counterfactual array axes are [layout, first action, second action, ...]."""
    root = Branch(e, net).until(0)
    rows = []
    for a in range(COUNT):
        child = root.take()
        child.layer.policy = fixed(a, 0)
        middle = child.until(1)
        leaves = []
        for b in range(COUNT):
            if not (middle.e.status == 0).any() and leaves:
                leaves.append(leaves[0])
                continue
            leaf = middle.take()
            leaf.layer.policy = fixed(a, b)
            leaves.append(leaf.finish())
        rows.append({k: np.stack([v[k] for v in leaves], axis=1) for k in leaves[0]})
    raw = {k: np.stack([r[k] for r in rows], axis=1) for k in rows[0]}
    states = raw.pop("state")
    ticks = raw.pop("tick")
    for value in (states, ticks, raw["match"], raw["wrong"]):
        if not (
            (value[:, :, :, 0] == value[:, 0:1, 0:1, 0]).all()
            and (value[:, :, :, 1] == value[:, :, 0:1, 1]).all()
        ):
            raise RuntimeError("branch affected a pre-action observable")
    if not (raw["target"][..., 0] == raw["target"][:, :, 0:1, 0]).all():
        raise RuntimeError("subsequent action changed an earlier contact")
    return dict(
        **raw,
        x1=states[:, 0, 0, 0],
        x2=states[:, :, 0, 1],
        t1=ticks[:, 0, 0, 0],
        t2=ticks[:, :, 0, 1],
    )
