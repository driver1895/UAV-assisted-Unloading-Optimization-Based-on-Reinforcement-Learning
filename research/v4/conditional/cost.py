"""Terminal mission-level risk. Never used in the action observation."""

import numpy as np
from ..braking.safety import tail_mean
from .spec import ALPHA, WEIGHT


def severity(status, speed):
    if (
        not np.isin(status, [1, 2, 3, 4]).all()
        or not np.isfinite(speed).all()
        or (speed < 0).any()
    ):
        raise ValueError("expected completed missions with physical speeds")
    return np.where(status == 1, 0.0, np.where(status == 4, 1.0, (speed / 3.0) ** 2))


def risk(cost):
    return (1 - WEIGHT) * np.mean(cost) + WEIGHT * tail_mean(cost, ALPHA)


def surrogate(cost, eta):
    # The quantile is fixed during the rollout. A constant eta term has no
    # policy gradient. Reported CVaR is always computed directly on all missions.
    return (1 - WEIGHT) * cost + WEIGHT * (eta + np.maximum(cost - eta, 0.0) / ALPHA)
