"""Existing first-gate decision with the forward, vertical and cap effects isolated."""

from ..approach.runtime import apply, SIGNS, TwoGate
from ..intervention.adjust import combine
from ..intervention.features import brake


def action(cmd, active, choice, elapsed, arm):
    if arm == "O":
        return cmd
    if arm == "V":
        return apply(cmd, active, choice % 3, elapsed)
    if arm == "C":
        return apply(cmd, active, choice, elapsed)
    slow = choice >= 3
    if arm in ("U", "R"):
        out = combine(cmd, active, slow, SIGNS[choice % 3], elapsed)
        if arm == "R":
            out[:, 0] = (cmd[:, 0] + out[:, 0]) / 2
        return out
    if arm in ("B", "H"):
        out = brake(cmd, active & slow)
        if arm == "H":
            out[:, 0] = (cmd[:, 0] + out[:, 0]) / 2
        return out
    raise ValueError(arm)


class HalfBrake(TwoGate):
    """Candidate R. No new weights, state, timing input or scene access."""

    @staticmethod
    def command(cmd, active, choice, elapsed):
        return action(cmd, active, choice, elapsed, "R")
