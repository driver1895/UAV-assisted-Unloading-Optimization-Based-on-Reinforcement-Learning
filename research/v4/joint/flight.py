"""Closed-loop evaluation and a read-only, pre-command record for the risk monitor."""

from functools import lru_cache
import numpy as np
import torch
from ..braking.safety import terminal
from ..conditional.gates import GateLayer, fixed
from ..conditional.improve import Improvement
from ..conditional.pilot import Pilot, physical
from ..conditional.world import episode
from ..dynamic.control import command, reference
from ..dynamic.options import delivered
from ..dynamic.scene import GOAL, HZ, CFG
from ..window.collect import labels
from .policy import Actor, Heads
from .predict import Forecast
from .screen import guide
from .spec import RUN, ROOT, old, sha, inherited
from .train import at, VERSION

BASE = {
    "P": "prior",
    "Q": "prior",
    "G": "prior",
    "H": "shrink",
    "C": "center",
    "W": "window",
    "N": "mean",
    "V": "mean",
}
ARMS = tuple(BASE) + ("B", "S", "M", "J")
SOURCES = ROOT / "heads"


def path(seed, arm, step):
    exported = at(SOURCES, seed, arm, step)
    return exported if exported.is_file() else at(RUN / "cpu", seed, arm, step)


@lru_cache(maxsize=36)
def load(seed, arm, step=96):
    model = Heads(seed).eval()
    if arm == "B":
        return model
    if arm not in ("M", "S", "J"):
        raise ValueError(arm)
    ck = torch.load(path(seed, arm, step), weights_only=True, map_location="cpu")
    sig = ck["identity"]
    if (sig["seed"], sig["arm"], sig["version"], sig["profile"], ck["step"]) != (
        seed,
        arm,
        VERSION,
        "cpu",
        step,
    ):
        raise ValueError("wrong learned policy")
    for p in (inherited(seed), ROOT / "timing.pt", ROOT / "forecast.pt"):
        if sig["files"][p.relative_to(ROOT.parent).as_posix()] != sha(p):
            raise RuntimeError("policy dependency changed")
    model.load_state_dict(ck["heads"])
    return model


@lru_cache(maxsize=1)
def paired():
    return Improvement("Q")


class Monitor:
    """The policy is blind to this observer. Its records are frozen before stepping."""

    def __init__(self, n, layer):
        self.aux = np.zeros((n, 2, 3, 2, 3), "f")
        self.layer = layer
        self.target = np.zeros((n, 2, 2), "f")
        self.eta = np.zeros((n, 2))

    def record(self, o, pred):
        k, g = np.nonzero(self.layer.tick == np.rint(o.time * HZ).astype(int)[:, None])
        if len(k):
            for j, d in enumerate((-0.15, 0.0, 0.15)):
                self.aux[k, g, j] = pred.at(
                    o.time[k] + np.maximum(0.0, o.eta[k] + d), k
                )
            self.target[k, g] = o.target[k] - GOAL[1:]
            self.eta[k, g] = o.eta[k]

    def finish(self, e):
        p = self.layer
        lab = labels(e, p.plane, p.position, p.tick)
        # Operational feedback uses a measured plane and terminal odometry only.
        fired = p.tick >= 0
        feedback = np.where(fired, e.pose[:, 0, None] < p.plane + 0.69, -1).astype(
            np.int8
        )
        actual = np.where(lab["match"], e.passed[:, None] <= np.arange(2), -1).astype(
            np.int8
        )
        t = p.tick + np.rint(HZ * self.eta).astype(int)
        ok = lab["match"] & (t < len(e.path[0]))
        truth = (
            e.path[
                np.arange(e.n)[:, None], np.clip(t, 0, len(e.path[0]) - 1), np.arange(2)
            ]
            - GOAL[1:]
        )
        return dict(
            x=p.state,
            aux=self.aux,
            feedback=feedback,
            actual=actual,
            wrong=lab["wrong"],
            mask=ok,
            truth=np.where(ok[:, :, None], truth, 0.0).astype("f"),
            prior=self.target,
            reached=e.pose[:, 0, None] >= e.frame[:, :, 0] - CFG.radius,
            decision=p.tick,
        )


@torch.no_grad()
def run(e, seed, arm, step=96, monitor=False):
    if arm not in ARMS:
        raise ValueError(arm)
    ep = episode(e)
    joint = arm not in BASE
    if joint:
        policy = Actor(seed, load(seed, arm, step), e.n)
        bank = policy.forecast
        bc = load(seed, "B")
    else:
        pilot = Pilot(old(seed))
        bank = Forecast(e.n) if monitor or arm in ("N", "W", "V", "C", "H") else None
    layer = (
        GateLayer(e.n, paired() if arm == "Q" else fixed(0, 0))
        if monitor or arm == "Q"
        else None
    )
    shadow = Monitor(e.n, layer) if monitor else None
    dt = np.zeros(e.n, int)
    diff = dt.copy()
    sq = np.zeros((e.n, 3))
    while (e.status == 0).any():
        o = ep.observe()
        teacher = ep.slots(o)
        if joint:
            cmd, slots, info = policy.step(o)
            ctx, rem, _, _, _, state, _, _ = info
            k = o.eligible
            diff[k] += slots[k] != bc.slow(state).argmax(1).numpy()
            base_cmd = physical(
                policy.forecast.view(o, "window")[0], bc.mean(ctx, rem).numpy()
            )
            sq += o.active[:, None] * (cmd - base_cmd) ** 2
            dt += slots != teacher
        else:
            slots = teacher
            view = o
            if bank is not None:
                bank.update(o)
                view = bank.view(o, BASE[arm])[0]
            if arm == "G":
                cmd = command(view, reference(view))
            elif arm == "V":
                cmd = guide(view)
            else:
                cmd = pilot.step(view, slots)[0]
        if layer is not None:
            cmd = layer.step(o, delivered(e), cmd)
        if monitor:
            shadow.record(o, bank)
        e.step(cmd, slots)
    extra = shadow.finish(e) if monitor else {}
    return dict(
        **terminal(e),
        events=e.decisions,
        counts=e.actions,
        expired=e.expired,
        bc_diff=diff,
        dt_diff=dt,
        sq=sq,
        steps=e.steps,
        **extra,
    )
