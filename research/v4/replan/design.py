"""Matched held-out layouts and sensor workload. The policy never sees the assignment."""

import numpy as np
from .spec import PANELS

LIMITS = ("cut", "eight", "six")
N = 640


def study(panel, condition):
    if panel not in PANELS or condition not in (*LIMITS, "track"):
        raise ValueError("unknown test")
    track = condition == "track"
    rng = np.random.default_rng([49250, int(track)])
    z = np.concatenate([rng.permutation(32) for _ in range(N // 32)])
    times = rng.integers(10, 47, N) * 20
    budget = np.full(N, 6 if condition == "six" else 8)
    if track:
        budget = np.where(z < 16, z // 4 + 6, 8)
        times = np.where(z < 16, -1, times)
    elif condition != "cut":
        times.fill(-1)
    return dict(
        keys=(860001 if track else 850001) + np.arange(N),
        panels=np.full(N, panel),
        codes=z % 4,
        budget=budget,
        shock=times,
    )
