"""CPU 6-DoF quadrotor reference. Body FLU / world z-up, ideal thrust and torques."""

from copy import deepcopy
from math import atan2, ceil, cos, sin
import numpy as np
from aeronav.config import Config
from aeronav.env.sensors import Camera
from ..active_env import LocalMap, View
from ..active_probe import Trigger, angle_error


def skew(w):
    x, y, z = w
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def expmap(w):
    angle = float(w @ w) ** 0.5
    if angle < 1e-9:
        return np.eye(3) + skew(w)
    k = skew(w / angle)
    return np.eye(3) + sin(angle) * k + (1 - cos(angle)) * (k @ k)


def rays(camera):
    left, u = np.meshgrid(camera.left, camera.up)
    b = np.stack((np.ones_like(left), left, u), -1).reshape(-1, 3)
    return b / np.linalg.norm(b, axis=1, keepdims=True)


def depth(world, pos, directions, cfg):
    """Unit rays. Segment length and surface flag, including known free range."""
    wall = np.where(directions > 0, world.size, 0.0)
    parallel = np.abs(directions) < 1e-12
    inv = 1 / np.where(parallel, 1.0, directions)
    dist = np.where(parallel, np.inf, (wall - pos) * inv).min(1)
    for low, high in world.boxes:
        a, b = (low - pos) * inv, (high - pos) * inv
        outside = (pos < low) | (pos > high)
        enter = np.where(
            parallel, np.where(outside, np.inf, -np.inf), np.minimum(a, b)
        ).max(1)
        leave = np.where(parallel, np.inf, np.maximum(a, b)).min(1)
        dist = np.minimum(dist, np.where((enter > 0) & (enter <= leave), enter, np.inf))
    known = (dist >= cfg.near) & np.isfinite(dist)
    return np.where(known, np.minimum(dist, cfg.far), 0), known & (dist <= cfg.far)


class Flight:
    """Velocity tracking controller at 100 Hz, rigid body at 200 Hz."""

    mass = 1.0
    inertia = np.array([0.006, 0.006, 0.011])
    gravity = np.array([0.0, 0.0, 9.81])

    def __init__(
        self,
        world,
        cfg=Config(width=41, height=21, fov_deg=60, far=6, delay_ms=100),
        deadline=40,
    ):
        if cfg.odom_noise or cfg.jitter_ms or cfg.delay_ms <= 0:
            raise ValueError("fixed positive service, ideal odometry")
        world.validate(cfg.radius)
        self.cfg, self.world = cfg, world
        self.pos = world.start.copy().astype(float)
        self.vel = np.zeros(3)
        self.R = np.eye(3)
        self.omega = np.zeros(3)
        self.yaw = self.rate = self.tick = self.dwell = 0
        self.deadline = ceil(deadline * cfg.physics_hz)
        self.stride = cfg.physics_hz // cfg.policy_hz
        self.service = ceil(cfg.delay_ms * cfg.physics_hz / 1000)
        self.map = LocalMap(self.pos)
        self.camera = Camera(cfg)
        self.body = rays(self.camera)
        self.trigger = Trigger()
        self.pending = self.outcome = self.last = None
        self.log = []
        self.cloud = np.empty((0, 3))
        self.points = np.empty((0, 2))
        self.vz = 0.0
        self.obs = self.receive()

    def fork(self):
        return deepcopy(self)

    def receive(self):
        fresh = completed = False
        if self.pending is not None and self.tick >= self.trigger.due:
            capture, pos, dirs, end, hit, mask = self.pending
            self.pending = None
            completed = True
            if not mask:
                self.last = capture
                fresh = True
                self.map.fuse(pos, dirs, end, hit, self.cfg.near)
                self.cloud = pos + dirs[hit] * end[hit, None]
                self.points = self.cloud[
                    abs(self.cloud[:, 2] - self.pos[2]) <= self.cfg.radius, :2
                ].copy()
        age = -1 if self.last is None else (self.tick - self.last) / self.cfg.physics_hz
        return View(
            tuple(self.pos[:2]),
            tuple(self.vel[:2]),
            tuple(self.world.goal[:2]),
            self.yaw,
            self.rate,
            age,
            self.pending is not None,
            fresh,
            completed,
            self.points.copy(),
            self.tick / self.cfg.physics_hz,
        )

    def control(self, cmd, heading):
        c = self.cfg
        goal = cmd * min(1.0, c.max_speed / max(1e-9, np.linalg.norm(cmd)))
        acc = (goal - self.vel) / c.tau
        acc *= min(1.0, c.max_accel / max(1e-9, np.linalg.norm(acc)))
        target = acc + self.gravity
        axis = self.R[:, 2]
        self.thrust = np.clip(self.mass * (axis @ target), 0.0, 2 * self.mass * 9.81)
        tilt = self.R.T @ (target / np.linalg.norm(target))
        yaw = np.clip(
            5 * angle_error(heading, self.yaw), -c.max_yaw_rate, c.max_yaw_rate
        )
        desired = np.array([-16 * tilt[1], 16 * tilt[0], yaw])
        self.torque = np.clip(45 * self.inertia * (desired - self.omega), -0.6, 0.6)

    def integrate(self):
        dt = 1 / self.cfg.physics_hz
        acc = self.thrust / self.mass * self.R[:, 2] - self.gravity
        omega_dot = (
            self.torque - skew(self.omega) @ (self.inertia * self.omega)
        ) / self.inertia
        delta = (self.vel + 0.5 * dt * acc) * dt
        fraction, self.outcome = self.world.sweep(
            self.pos, self.pos + delta, self.cfg.radius
        )
        duration = fraction * dt
        self.pos += fraction * delta
        self.vel += duration * acc
        self.R = self.R @ expmap((self.omega + 0.5 * duration * omega_dot) * duration)
        self.omega += duration * omega_dot
        yaw = atan2(self.R[1, 0], self.R[0, 0])
        self.rate = angle_error(yaw, self.yaw) / max(duration, 1e-12)
        self.yaw = yaw
        self.tick += 1
        self.dwell = (
            self.dwell + 1
            if np.linalg.norm(self.world.goal - self.pos) <= self.cfg.goal_radius
            else 0
        )
        if not self.outcome and self.dwell >= ceil(
            self.cfg.physics_hz * self.cfg.dwell_s
        ):
            self.outcome = "success"
        if not self.outcome and self.tick >= self.deadline:
            self.outcome = "timeout"

    def step(self, a, *, mask=False):
        if self.outcome:
            raise RuntimeError("terminal")
        cmd = np.array([a.vx, a.vy, self.vz], float)
        if not np.isfinite(cmd).all() or not np.isfinite(a.heading):
            raise ValueError("nonfinite command")
        due = self.trigger.step(
            self.tick, self.yaw, a.heading, self.rate, a.request, self.service
        )
        status = "skip" if not a.request else ("busy" if self.pending else "turn")
        if due is not None:
            assert self.pending is None
            dirs = self.body @ self.R.T
            end, hit = depth(self.world, self.pos, dirs, self.cfg)
            self.pending = (self.tick, self.pos.copy(), dirs, end, hit, mask)
            status = "capture"
        self.log.append((self.tick, status, due))
        for k in range(self.stride):
            if k % (self.cfg.physics_hz // self.cfg.control_hz) == 0:
                self.control(cmd, a.heading)
            self.integrate()
            if self.outcome:
                break
        self.map.move(self.pos)
        self.obs = self.receive()
        return self.obs
