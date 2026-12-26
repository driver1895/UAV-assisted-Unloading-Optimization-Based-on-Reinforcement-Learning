"""Portable row-wise inference for frozen heads. Validated against every archived policy choice."""

from functools import lru_cache
import numpy as np
from ..policy import Policy, PPO, inputs, refine, FIXED


@lru_cache(maxsize=64)
def parameters(m):
    def array(t):
        return t.detach().cpu().numpy().astype(float)

    return (
        array(m.mu),
        array(m.sd),
        [
            (array(layer.weight), array(layer.bias))
            for layer in m.body
            if hasattr(layer, "weight")
        ],
    )


def forward(m, x):
    mu, sd, weights = parameters(m)
    z = ((x.astype(float) - mu) / sd).clip(-5, 5)
    for i, (w, b) in enumerate(weights):
        z = np.einsum("ni,ki->nk", z, w, optimize=False) + b
        if i < len(weights) - 1:
            z = z / (1.0 + np.exp(-z))
    return z[:, :-1]


def stable(group, x):
    v = np.mean([forward(m, x) for m in group], axis=0)
    if not np.isfinite(v).all():
        raise ValueError("nonfinite score")
    return v


class StablePolicy(Policy):
    def schedule(self, x):
        if self.arm in FIXED or self.arm in ("gain_only", "immediate_gain"):
            return super().schedule(x)
        return stable(self.nets[0], inputs(x, 0, self.source)).argmax(1)

    def respond(self, x):
        if self.arm in FIXED or self.arm in ("schedule", "cf_time"):
            return super().respond(x)
        q = stable(self.nets[1], inputs(x, 1, self.source))
        if self.source in PPO:
            return 2 / (1 + np.exp(-q[:, 0].clip(-5, 5)))
        return refine(q, self.arm == "grid")
