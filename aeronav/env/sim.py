"""Deterministic CPU reference backend. Integer ticks govern all event times."""

from copy import deepcopy
from dataclasses import dataclass
from math import ceil
import numpy as np
from ..config import Config
from .world import warehouse
from .sensors import Camera, Frame, FrameQueue, rotation


def limit(v, bound):
    return v * (bound / max(bound, np.linalg.norm(v)))


@dataclass(frozen=True)
class Observation:
    depth: np.ndarray
    valid: np.ndarray
    goal: np.ndarray  # relative, in current body axes
    velocity: np.ndarray
    previous: np.ndarray  # previous limited command
    displacement: np.ndarray  # since capture, in capture axes
    delta_yaw: float
    age: float  # seconds, -1 at cold start
    fresh: bool


class Sim:
    def __init__(self, cfg=Config()):
        self.cfg = cfg
        self.camera = Camera(cfg)
        self.stride = cfg.physics_hz // cfg.policy_hz
        self.inner = cfg.physics_hz // cfg.control_hz

    def reset(self, scene="pillars", seed=0, *, drops=(), world=None):
        self.world = (
            world if world is not None else warehouse(scene, seed, self.cfg.radius)
        )
        self.world.validate(self.cfg.radius)
        self.seed = seed
        r1, r2 = np.random.SeedSequence([seed, 371]).spawn(2)
        self.timing = np.random.default_rng(r1)
        self.odometry = np.random.default_rng(r2)
        self.queue = FrameQueue()
        self.drops = frozenset(drops)  # delivery slots discarded, not capture IDs
        self.tick = self.dwell = self.decisions = 0
        self.outcome = None
        self.pos = self.world.start.copy().astype(float)
        self.vel = np.zeros(3)
        self.yaw = 0.0
        self.previous = np.zeros(4)
        self.deadline = ceil(
            self.cfg.physics_hz
            * (
                3
                + self.cfg.timeout_scale * self.world.length / self.cfg.reference_speed
            )
        )
        self.physics_log = []
        self.obs = self._observe()
        return self.obs

    def fork(self, missed=0):
        """Copy the decision state, then suppress the next 'missed' delivery slots."""
        if type(missed) is not int or missed < 0:
            raise ValueError("missed must be a nonnegative integer")
        child = deepcopy(self)
        child.drops = self.drops.union(
            range(self.decisions + 1, self.decisions + 1 + missed)
        )
        return child

    def _observe(self):
        c = self.cfg
        jitter = self.timing.integers(-c.jitter_ms, c.jitter_ms + 1)
        latency = int(ceil(max(0, c.delay_ms + int(jitter)) * c.physics_hz / 1000))
        estimate = self.pos + self.odometry.normal(0, c.odom_noise, 3)
        depth, valid = self.camera.render(self.world, self.pos, self.yaw)
        self.queue.pending.append(
            Frame(
                self.decisions,
                self.tick,
                self.tick + latency,
                depth,
                valid,
                np.r_[estimate, self.yaw],
            )
        )
        fresh = self.queue.receive(self.tick, self.decisions in self.drops)
        f = self.queue.latest
        if f is None:
            depth = np.zeros_like(depth)
            valid = np.zeros_like(valid)
            age, translation, angle = -1.0, np.zeros(3), 0.0
        else:
            depth, valid = f.depth.copy(), f.valid.copy()
            age = (self.tick - f.capture) / c.physics_hz
            translation = rotation(f.pose[3]).T @ (estimate - f.pose[:3])
            angle = self.yaw - f.pose[3]
        inv = rotation(self.yaw).T
        return Observation(
            depth,
            valid,
            inv @ (self.world.goal - estimate),
            inv @ self.vel,
            self.previous.copy(),
            translation,
            angle,
            age,
            fresh,
        )

    def step(self, command):
        """One 20 Hz decision. Command is body vx, vy, vz (m/s), yaw rate (rad/s)."""
        if self.outcome:
            raise RuntimeError("Reset after terminal step")
        a = np.asarray(command, dtype=float)
        if a.shape != (4,) or not np.isfinite(a).all():
            raise ValueError("Expected four finite command components")
        c = self.cfg
        linear = limit(a[:3], c.max_speed)
        yaw_rate = float(np.clip(a[3], -c.max_yaw_rate, c.max_yaw_rate))
        cmd = np.r_[linear, yaw_rate]
        dist0 = np.linalg.norm(self.world.goal - self.pos)
        self.physics_log = []
        dt = 1 / c.physics_hz
        for k in range(self.stride):
            if k % self.inner == 0:
                target = rotation(self.yaw) @ linear
                acc = limit((target - self.vel) / c.tau, c.max_accel)
            new_vel = limit(self.vel + acc * dt, c.max_speed)
            delta = 0.5 * (self.vel + new_vel) * dt
            fraction, event = self.world.sweep(self.pos, self.pos + delta, c.radius)
            self.pos += delta * fraction
            self.vel += (new_vel - self.vel) * fraction
            self.yaw += yaw_rate * dt * fraction
            self.tick += 1
            dist = np.linalg.norm(self.world.goal - self.pos)
            self.dwell = self.dwell + 1 if dist <= c.goal_radius else 0
            if event:
                self.outcome = event
            elif self.dwell >= ceil(c.dwell_s * c.physics_hz):
                self.outcome = "success"
            elif self.tick >= self.deadline:
                self.outcome = "timeout"
            self.physics_log.append(
                (self.tick, *self.pos, *self.vel, self.yaw, *cmd, self.outcome)
            )
            if self.outcome:
                break
        reward = (
            2 * (dist0 - dist)
            - 0.1 * len(self.physics_log) * dt
            - 0.01
            * np.sum(
                ((cmd - self.previous) / np.array([c.max_speed] * 3 + [c.max_yaw_rate]))
                ** 2
            )
            + {
                None: 0,
                "success": 10,
                "collision": -10,
                "boundary": -10,
                "timeout": -5,
            }[self.outcome]
        )
        self.previous = cmd
        self.decisions += 1
        self.obs = self._observe()
        return (
            self.obs,
            float(reward),
            self.outcome is not None,
            {"outcome": self.outcome},
        )
