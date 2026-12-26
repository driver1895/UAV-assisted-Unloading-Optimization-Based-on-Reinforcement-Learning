"""CPU contracts only. No changes to phase-2 Sim or its observation stream."""

from dataclasses import dataclass, replace
from math import atan2, sin, cos, radians
import numpy as np

from aeronav.env.sensors import Camera


def angle_error(target, yaw):
    return atan2(sin(target - yaw), cos(target - yaw))


@dataclass
class Trigger:
    """Step once per policy tick, after delivery. No waiting room."""

    due: int = 0
    stable: int = 0

    def step(self, tick, yaw, target, measured_rate, request, service_ticks):
        if service_ticks <= 0:
            raise ValueError("positive service time required")
        ready = (
            abs(angle_error(target, yaw)) <= radians(2) and abs(measured_rate) <= 0.1
        )
        self.stable = self.stable + 1 if ready else 0
        if not request or self.stable < 2 or tick < self.due:
            return None
        self.due = tick + service_ticks
        return self.due


def active_depth(cfg, world, pos, yaw, dropout=False):
    """Bounded box world, camera outside solids. Output free interval end and hit.
    Zero end means no evidence. Never expose distances beyond far to the actor.
    """
    raw = Camera(replace(cfg, near=1e-8, far=float(np.linalg.norm(world.size)) + 1))
    z, valid = raw.render(world, pos, yaw)
    radius = z * np.sqrt(1 + raw.left**2 + raw.up[:, None] ** 2)
    known = (
        valid & np.isfinite(radius) & (radius >= cfg.near) & ~np.asarray(dropout, bool)
    )
    return np.where(known, np.minimum(radius, cfg.far), 0), known & (radius <= cfg.far)


def ray_evidence(entry, exit_, end, hit, near):
    """One ray, precomputed voxel intersection distances in metres.
    Half-open cells along the ray. +1 occupied, -1 free, 0 unknown.
    """
    entry, exit_ = np.asarray(entry), np.asarray(exit_)
    occupied = hit & (entry <= end) & (end < exit_)
    free = np.maximum(entry, near) < np.minimum(exit_, end)
    return np.where(occupied, 1, np.where(free, -1, 0))
