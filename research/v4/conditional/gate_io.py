"""Row-local deployment and provenance checks, independent of the simulator state."""

import json
import numpy as np
from ..approach.encoding import predict, logit, sigmoid
from ..intervention.model import softmax
from ..window.history import history_features
from ..window.forecast import travel, LAG, HALF
from .spec import ROOT, sha
from .gates import COUNT

GROOT = ROOT / "gate"
GATE_ARMS = ("U", "K")
EPOCHS = (4, 8, 16, 24)
MEMBERS = (0, 1, 2)


def design(x, g):
    if x.ndim != 2 or x.shape[1] != 66 or (x[:, 58:60] != 0).any():
        raise ValueError("expected pre-action packets, no intervention information")
    # Relative aperture on the nominal path. The model gets all pre-commitment
    # cues including current nominal velocities, never the final pulse or post-state.
    h = travel(x)[:, [0, 2, 4], None]
    centre = x[:, None, 2:4] + (h - x[:, None, 65:66]) * x[:, None, 4:6]
    u = x[:, None, 56:58]
    pos = (
        x[:, None, 47:49]
        + u * h
        + (x[:, None, 50:52] - u) * LAG * (-np.expm1(-h / LAG))
    )
    relative = (centre - pos) / HALF
    slots = np.broadcast_to(g, (len(x),))
    if not np.isin(slots, (0, 1)).all():
        raise ValueError("invalid gate ordinal")
    return np.column_stack(
        [
            history_features(x),
            x[:, 2:12],
            slots,
            relative.reshape(len(x), -1),
            np.abs(relative).max(1),
            relative[:, -1] - relative[:, 0],
            relative[:, 1] * x[:, 4:6],
        ]
    ).astype("f")


def infer(net, z):
    p = predict(net, z, True).astype(float)
    actions = softmax(p[:, :, :COUNT]).mean(0)
    law = softmax(p[:, :, COUNT:].reshape(len(p), len(z), COUNT, 6)).mean(0)
    return actions, law


def calibrate(law, params):
    """Monotone correction to the marginal gate-collision risk, holding depth shares fixed."""
    p = law[:, :, :5].sum(-1)
    q = sigmoid(logit(p) * params[..., 0] + params[..., 1])
    new = np.concatenate(
        (law[:, :, :5] * (q / p.clip(1.0e-16))[:, :, None], (1 - q)[:, :, None]),
        axis=-1,
    )
    if (
        not np.isfinite(new).all()
        or (new < 0).any()
        or not np.allclose(new.sum(-1), 1, atol=1.0e-7)
    ):
        raise ValueError("invalid calibrated contact distribution")
    return new


def verify_gate():
    conf = json.loads((GROOT / "locked.json").read_text(encoding="utf8"))
    expected = {"U.npz", "K.npz", "screen.csv"}
    if set(conf["files"]) != expected or conf["motion"] != sha(
        ROOT / "motion_lock.json"
    ):
        raise ValueError("incompatible gate and motion policies")
    for name, value in conf["files"].items():
        if sha(GROOT / name) != value:
            raise ValueError("gate checkpoint changed")
    return conf


class GatePolicy:
    """Outputs probabilities for all actions without using realized contact or the chosen action."""

    def __init__(self, name):
        if name not in GATE_ARMS:
            raise ValueError(name)
        verify_gate()
        with np.load(GROOT / (name + ".npz"), allow_pickle=False) as f:
            self.net = dict(f)
        if not all(np.isfinite(v).all() for v in self.net.values()):
            raise ValueError("invalid model")

    def forecast(self, x, gate):
        pi, law = infer(self.net, design(x, gate))
        return pi, calibrate(law, self.net["prior"][gate])

    def __call__(self, x, gate):
        return self.forecast(x, gate)[0].argmax(1)
