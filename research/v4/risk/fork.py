"""Save exact pre-decision states before evaluating six legal motion continuations."""

from copy import copy
import numpy as np
import torch
from ..dynamic.target_world import Episode
from ..dynamic.target_eval import make
from ..dynamic.options import delivered
from ..dynamic.passage import later
from ..dynamic.inputs import H
from .motion import K, Fixed, ENTRANCE, Approach


class Batch:
    def __init__(self, e, correction, predictor, source, seed):
        self.e = e
        self.ep = Episode(e, correction, True)
        self.agent = make(source, seed, "M")
        self.motion = Approach(e.n, predictor)

    def objects(self):
        return (
            self.e,
            self.e.track,
            self.ep.history,
            self.ep.state,
            self.motion,
            self.motion.memory,
        )

    def copy_lanes(self, other, ids):
        for dst, src in zip(self.objects(), other.objects()):
            for k, v in vars(src).items():
                if isinstance(v, np.ndarray):
                    getattr(dst, k)[ids] = v[ids]
        if other.agent.hidden is not None:
            self.agent.hidden[:, ids] = other.agent.hidden[:, ids]

    def take(self, index):
        b = copy(self)
        b.e = self.e.take(index)
        b.ep = Episode(b.e, self.ep.estimator, True)
        b.motion = Approach(b.e.n, self.motion.model)
        for dst, src in list(zip(b.objects(), self.objects()))[2:]:
            for k, v in vars(src).items():
                if isinstance(v, np.ndarray):
                    setattr(dst, k, v[index])
        b.agent = self.agent.take(index)
        return b

    def advance(self, plan, raw):
        o = self.ep.estimator.apply(raw, self.ep.history)
        slots = self.ep.slots(o)
        o = self.motion.observe(o, delivered(self.e), plan)
        d = self.agent.decide(o, slots)
        self.e.step(self.motion.command(d.cmd), d.slots)

    def until(self, stage, plan):
        e = self.e
        saved = self.take(np.arange(e.n))
        if saved.agent.hidden is None:
            saved.agent.hidden = torch.zeros(1, e.n, H)
        retired = np.zeros(e.n, bool)
        while (e.status == 0).any():
            raw = e.observe()
            second = later(raw) | self.motion.later
            event = raw.active & raw.known & (raw.dist <= ENTRANCE) & (raw.dist > 0)
            # If the first gate was never observed, preserve its continuation
            # at the following decision with the unused first choice duplicated.
            k = np.flatnonzero(event & (second if stage else True))
            if len(k):
                assert not retired[k].any()
                saved.copy_lanes(self, k)
                retired[k] = True
                e.status[k] = 4
                e.fresh[k] = False
                if (e.status != 0).all():
                    break
                raw = e.observe()
            self.advance(plan, raw)
        saved.copy_lanes(self, np.flatnonzero(~retired))
        assert np.array_equal(saved.e.status == 0, retired)
        return saved


def grid_rollouts(e, correction, predictor, source, seed, metrics):
    n = e.n
    pre = Batch(e, correction, predictor, source, seed)
    first = pre.until(0, Fixed(np.zeros((n, 2), int)))
    ids = np.tile(np.arange(n), K)
    clones = first.take(ids)
    for obj in clones.objects():
        for v in vars(obj).values():
            if isinstance(v, np.ndarray):
                assert np.array_equal(v, v[:n][ids])
    assert torch.equal(clones.agent.hidden, clones.agent.hidden[:, :n][:, ids])
    plan = Fixed(np.column_stack([np.repeat(np.arange(K), n), np.zeros(K * n, int)]))
    second = clones.until(1, plan)
    records = []
    # Keep the six alternative second actions at identical batch dimensions.
    for j in range(K):
        b = second.take(np.arange(K * n))
        plan.choices[:, 1] = j
        while (b.e.status == 0).any():
            b.advance(plan, b.e.observe())
        records.append(
            dict(
                metrics=metrics(b.e),
                tick=b.motion.tick,
                action=b.motion.action,
                state=b.motion.state,
            )
        )
    result = {
        k: np.stack([r[k].reshape(K, n, *r[k].shape[1:]) for r in records], axis=1)
        for k in records[0]
    }
    for key in ("state", "tick"):
        x = result[key]
        # Compare the public state before each respective choice.
        np.testing.assert_allclose(
            x[:, :, :, 0] - x[0, 0, :, 0],
            0,
            atol=2e-6 if key == "state" else 0,
            rtol=0,
            err_msg=key,
        )
        assert (x[:, :, :, 1] == x[:, :1, :, 1]).all()
    return result
