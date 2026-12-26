"""Body axes: forward, left, up. Pixel (0, 0) is the upper left."""

from dataclasses import dataclass
from math import sin, cos
import numpy as np


def rotation(yaw):
    c, s = cos(yaw), sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class Camera:
    """Pinhole depth measured along the optical axis, with an independent validity mask."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.focal = cfg.width / (2 * np.tan(np.deg2rad(cfg.fov_deg / 2)))
        self.left = (cfg.width / 2 - np.arange(cfg.width) - 0.5) / self.focal
        self.up = (cfg.height / 2 - np.arange(cfg.height) - 0.5) / self.focal

    def render(self, world, pos, yaw):
        # Each axis depends only on image column (x,y) or row (z).
        c, s = cos(yaw), sin(yaw)
        rays = (c - s * self.left, s + c * self.left, self.up)
        near, far, wall = [], [], []
        for i, ray in enumerate(rays):
            parallel = abs(ray) < 1e-12
            inv = 1.0 / np.where(parallel, 1.0, ray)
            wall.append(
                np.where(
                    parallel,
                    np.inf,
                    (np.where(ray > 0, world.size[i], 0) - pos[i]) * inv,
                )
            )
            a = world.boxes[:, 0, i, None] - pos[i]
            b = world.boxes[:, 1, i, None] - pos[i]
            outside = (a > 0) | (b < 0)
            near.append(
                np.where(
                    parallel,
                    np.where(outside, np.inf, -np.inf),
                    np.minimum(a * inv, b * inv),
                )
            )
            far.append(np.where(parallel, np.inf, np.maximum(a * inv, b * inv)))
        hit = np.minimum(np.minimum(wall[0], wall[1]), wall[2][:, None])
        enter = np.maximum(
            np.maximum(near[0], near[1])[:, None, :], near[2][:, :, None]
        )
        exit_ = np.minimum(np.minimum(far[0], far[1])[:, None, :], far[2][:, :, None])
        z = np.minimum(
            hit,
            np.where((exit_ >= enter) & (enter > 0), enter, np.inf).min(
                axis=0, initial=np.inf
            ),
        )
        valid = (z >= self.cfg.near) & (z <= self.cfg.far)
        return z.clip(self.cfg.near, self.cfg.far).astype(np.float32), valid


@dataclass
class Frame:
    number: int
    capture: int
    delivery: int
    depth: np.ndarray
    valid: np.ndarray
    pose: np.ndarray


class FrameQueue:
    def __init__(self):
        self.pending = []
        self.latest = None
        self.discarded = 0

    def receive(self, tick, blackout=False):
        due = [f for f in self.pending if f.delivery <= tick]
        self.pending = [f for f in self.pending if f.delivery > tick]
        self.discarded += len(due)
        if not due or blackout:
            return False
        candidate = max(due, key=lambda f: f.capture)
        if self.latest is not None and self.latest.capture >= candidate.capture:
            return False
        self.latest = candidate
        self.discarded -= 1
        return True
