"""Joint evaluation distribution shared by PyTorch and standalone ONNX clients."""

from dataclasses import replace
import numpy as np

from .scene import Case, generate
from .reflection import ReflectionFleet
from .service import set_service

REGIMES = ("smooth_wide", "mixed_wide", "smooth_blocks", "mixed_blocks")


def suite():
    return [(r, Case(i, "sway", 200, 8)) for r in REGIMES for i in range(28001, 28257)]


def make_fleet(items, engine="auto", spatial=True, *, fleet_type=ReflectionFleet):
    e = fleet_type([c for r, c in items], engine, spatial, prior=0.20)
    context = []
    for j, (regime, c) in enumerate(items):
        if regime not in REGIMES:
            raise ValueError("invalid evaluation regime")
        family, service = regime.split("_")
        rng = np.random.default_rng([441, c.seed])
        shift = rng.uniform(-1.35, 1.35, 2)
        e.frame[j, :, 0] += shift
        gate = int(rng.integers(2)) if family == "mixed" else -1
        if gate >= 0:
            _, path, _ = generate(replace(c, family="switch"))
            e.path[j, :, gate] = path[:, gate]
        set_service([c], e.service[j : j + 1], service)
        context.append(dict(x1=e.frame[j, 0, 0], x2=e.frame[j, 1, 0], turn_index=gate))
    return e, context
