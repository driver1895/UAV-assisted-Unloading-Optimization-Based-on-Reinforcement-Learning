"""Single evaluation path for references, adapted pilots and online gate policies."""

from functools import lru_cache
from ..approach.decision import load_policy
from ..braking.actions import HalfBrake
from ..braking.safety import terminal
from ..dynamic.control import command, reference
from ..dynamic.options import delivered
from .pilot import Pilot, read, network
from .spec import checkpoint, SEEDS
from .world import episode


@lru_cache(maxsize=20)
def model(profile, root, seed, name):
    if seed not in SEEDS:
        raise ValueError(seed)
    if name in ("frozen", "system"):
        return network(seed).eval()
    arm, step = name[0], int(name[1:])
    return read(checkpoint(profile, seed, arm, step, root), seed, arm, step, profile)


def fly(e, net=None, layer=None):
    ep = episode(e)
    pilot = None if net is None else Pilot(net)
    while (e.status == 0).any():
        o = ep.observe()
        slots = ep.slots(o)
        cmd = command(o, reference(o)) if pilot is None else pilot.step(o, slots)[0]
        if layer is not None:
            cmd = layer.step(o, delivered(e), cmd)
        e.step(cmd, slots)
    return terminal(e)


def evaluate(e, profile, root, seed, name):
    if name == "geometry":
        return fly(e)
    layer = HalfBrake(e.n, load_policy()) if name == "system" else None
    return fly(e, model(profile, root, seed, name), layer)
