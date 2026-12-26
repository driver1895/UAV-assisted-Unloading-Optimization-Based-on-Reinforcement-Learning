"""Direct controllers. All decisions are taken from successive public observations."""

import numpy as np
from ..braking.safety import terminal
from ..decision.options import fixed
from ..dynamic.scene import GOAL, HZ
from ..replan.control import Revision
from ..timing.audit import Pilot
from ..timing.experiment import PARENT, METRICS
from ..timing.control import event, encode, pack, posterior, updated, offset, geometry
from .tree import first, before
from .physics import SLOT, SPEED, AXES
from .policy import Agent


class Late:
    """4.9H tuned single-appointment baseline at both launch budgets."""

    def schedule(self, x):
        return geometry(x, 2.4, 0.5)

    def respond(self, x):
        return np.ones(len(x))


class Navigator:
    def __init__(self, n, agent):
        self.ctrl = Revision(n, fixed(*PARENT))
        self.agent = agent
        self.choice = np.full((n, 3), -1, int)
        self.times = np.full((n, 3), -1, int)
        self.prior = np.zeros((n, 30))
        self.post = np.zeros_like(self.prior)

    def step(self, o):
        cmd, slots = self.ctrl.step(o)
        f = self.ctrl.base.forecast
        a, b, c = self.choice.T
        entered = a >= 0
        revised = b >= 0
        slots[entered & o.eligible] = 0
        r = np.flatnonzero(entered & ~revised & updated(o))
        if len(r):
            self.prior[r] = pack(o, f, r)
        t = np.rint(o.time * HZ).astype(int)
        # A returned first image can authorize the last reservation on this very tick.
        for stage, select in enumerate(
            (~entered & first(o), entered & ~revised & event(o))
        ):
            k = np.flatnonzero(select)
            if not len(k):
                continue
            x = encode(o, f, slots, k)
            self.prior[k] = pack(o, f, k)
            j = self.agent.choose(x, stage)
            self.choice[k, stage] = j
            self.times[k, stage] = t[k]
            slots[k] = SLOT[j] if stage == 0 else j
        r = np.flatnonzero(revised & updated(o))
        if len(r):
            if np.any(c[r] >= 0):
                raise ValueError("double feedback")
            self.post[r], x = posterior(o, f, r, self.prior[r])
            c[r] = self.agent.choose(x, 2)
            self.times[r, 2] = t[r]
        active = (a >= 0) & o.active
        if not active.any():
            return cmd, slots
        early = (b < 0) & ((o.left >= 2) | ((o.left == 1) & ~o.eligible))
        u = before(o, self.prior, np.where(early, SPEED[a], 2.55))
        use = (c >= 0) & active
        if use.any():
            d = self.prior[use, 1] - o.xyz[use, 0]
            eta = np.maximum(0, (d + 0.16) / np.maximum(1.5, o.vel[use, 0]))
            stamp = (o.time[use] + eta) * HZ
            old = offset(self.prior[use], stamp)
            new = offset(self.post[use], stamp)
            target = old + AXES[c[use]] * (new - old)
            target[d <= -0.69] = 0.0
            motion = 3.4 * (GOAL[1:] + target - o.xyz[use, 1:]) - 0.3 * o.vel[use, 1:]
            u[use, 1:] = motion.clip([-1.45, -1.7], [1.45, 1.7])
        cmd[active] = u[active]
        return cmd, slots


def fly(e, arm, seed, cfg):
    if arm in ("parent", "late"):
        who = Pilot(e.n, None if arm == "parent" else Late())
    else:
        who = Navigator(e.n, Agent(arm, seed, cfg))
    while np.any(e.status == 0):
        e.step(*who.step(e.observe()))
    v = terminal(e)
    return {k: v[k] for k in METRICS}, who
