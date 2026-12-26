"""Isolated pre-4.9B ablation. Never used by the relative flight path."""


def second(o):
    return o.xyz[:, 0] + o.dist >= 11.0


def early(o, cutoff):
    """Old progress guards for the reference, follow-up and tuned schedules."""
    distance = {"reference": 11.0, "guard": 10.5}.get(cutoff, cutoff)
    return o.xyz[:, 0] < distance


def replay(fleet):
    """Select archived association and reservation rules before first exposure."""
    if fleet.ticks.any() or fleet.spent.any():
        raise ValueError("select replay at reset, not in flight")
    fleet.archived = True
    return fleet
