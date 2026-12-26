"""No oscillator templates. Preserve the delivered plane tracker and learned 4.9D mean."""

from functools import lru_cache
import numpy as np
from ..dynamic.vision import Tracks
from ..joint.predict import Forecast, decoder, WIDTH, HORIZONS


class Relative(Tracks):
    """The parent handles association and finite differences at capture time."""

    def update_bank(self, k, t, current, edges):
        # No sine, triangle or process-model update is used on this path.
        pass

    def forecast(self, seconds, available):
        # Unused legacy fields. A zero velocity when unknown and unit scale are neutral.
        return self.pos.copy(), self.vel.copy(), np.ones_like(self.pos)


@lru_cache(maxsize=1)
def params():
    net = decoder()
    select = np.arange(len(HORIZONS) * 2)[:, None] * WIDTH + np.arange(2)
    layers = []
    for j in (0, 2, 4):
        mod = net.net[j]
        w = mod.weight.detach().numpy().astype(float)
        b = mod.bias.detach().numpy().astype(float)
        if j == 4:
            w, b = w[select.ravel()], b[select.ravel()]
        layers.append((w, b))
    return net.mu.numpy(), net.sd.numpy(), layers


def decode(a):
    # Fixed per-row accumulation avoids changing a previous control input
    # simply because its batch has a different number of live descendants.
    mu, sd, layers = params()
    x = ((a - mu) / sd).clip(-5, 5).astype(float)
    for i, (w, b) in enumerate(layers):
        x = np.einsum("bi,ji->bj", x, w, optimize=False) + b
        if i != 2:
            x = x / (1.0 + np.exp(-x))
    v = x.reshape(len(a), len(HORIZONS), 2, 2)
    return v[..., 0].clip(-1.2, 1.2).astype("f"), (
        0.04 + np.logaddexp(0.0, v[..., 1])
    ).astype("f")


class Mean(Forecast):
    def update(self, o):
        k = self.track.observe(o)
        if len(k):
            mean, sd = decode(self.track.features(o, k))
            self.bank[k, :, :, 0] = mean
            self.bank[k, :, :, 1] = sd

    def view(self, o, mode="mean"):
        if mode != "mean":
            raise ValueError("mean and scale only")
        return super().view(o, mode)
