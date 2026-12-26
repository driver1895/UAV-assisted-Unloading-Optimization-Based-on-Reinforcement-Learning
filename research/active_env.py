"""Fixed-altitude CPU environment. Angles in radians, velocity in launch axes."""

from copy import deepcopy
from dataclasses import dataclass
from math import ceil, cos, sin, hypot
import numpy as np
from aeronav.config import Config
from aeronav.env.sensors import Camera
from .active_probe import active_depth, Trigger, angle_error


@dataclass(frozen=True)
class Action:
    vx: float
    vy: float
    heading: float
    request: bool = True


@dataclass(frozen=True)
class View:
    xy: tuple
    velocity: tuple
    goal: tuple
    yaw: float
    rate: float
    age: float
    busy: bool
    fresh: bool
    completed: bool
    points: np.ndarray  # delivered centre scan hits, launch axes
    time: float


class LocalMap:
    """0 unknown, -1 free, +1 occupied. Rolling xyz voxel window."""

    cell = 0.2

    def __init__(self, pos):
        self.data = np.zeros((120, 120, 20), np.int8)
        self.origin = np.floor(pos / self.cell).astype(int) - np.array([60, 60, 10])

    def move(self, pos):
        origin = np.floor(pos / self.cell).astype(int) - np.array([60, 60, 10])
        shift = self.origin - origin
        if shift.any():
            self.data = np.roll(self.data, shift, (0, 1, 2))
            for i, n in enumerate(shift):
                if n:
                    sl = [slice(None)] * 3
                    sl[i] = slice(None, n) if n > 0 else slice(n, None)
                    self.data[tuple(sl)] = 0
            self.origin = origin

    def channels(self):
        return self.data[None] == np.array([1, -1, 0])[:, None, None, None]

    def fuse(self, pos, dirs, end, hit, near):
        # Split each ray at every cell plane. Midpoints cover positive-length
        # intersections. Deduplicate coincident plane crossings at corners.
        end = end.ravel()
        hit = hit.ravel()
        start = pos / self.cell - self.origin
        v = dirs / self.cell
        boundaries = [np.full((len(end), 1), near), end[:, None]]
        for a in range(3):
            d = v[:, a, None]
            extent = d[:, 0] * end
            planes = np.arange(
                np.floor(start[a] + extent.min(initial=0)) + 1,
                np.ceil(start[a] + extent.max(initial=0)),
            )
            t = (planes - start[a]) / np.where(abs(d) < 1e-12, np.inf, d)
            boundaries.append(np.where((t > near) & (t < end[:, None]), t, near))
        t = np.sort(np.concatenate(boundaries, axis=1), axis=1)
        i, j = np.nonzero((np.diff(t) > 1e-9) & (end[:, None] >= near))
        mid = 0.5 * (t[i, j] + t[i, j + 1])
        for xyz, value in (
            (start + v[i] * mid[:, None], -1),
            (start + v[hit] * end[hit, None], 1),
        ):
            cells = np.floor(xyz).astype(int)
            valid = ((cells >= 0) & (cells < self.data.shape)).all(axis=1)
            idx = tuple(cells[valid].T)
            self.data[idx] = (
                np.maximum(self.data[idx], 1)
                if value == 1
                else np.where(self.data[idx] == 1, 1, -1)
            )


class Active:
    def __init__(
        self,
        world,
        cfg=Config(width=41, height=9, fov_deg=60, delay_ms=200),
        *,
        deadline=None,
        center_only=False,
    ):
        if cfg.odom_noise or cfg.jitter_ms or not cfg.delay_ms or cfg.height % 2 == 0:
            raise ValueError(
                "requires ideal odometry, positive fixed service and odd height"
            )
        if not world.start[2] == world.goal[2]:
            raise ValueError("level flight only")
        world.validate(cfg.radius)
        self.world, self.cfg = world, cfg
        self.center_only = center_only
        self.camera = Camera(cfg)
        self.pos = world.start.astype(float).copy()
        self.velocity = (0.0, 0.0)
        self.yaw = self.rate = self.tick = self.dwell = 0
        self.deadline = ceil(
            cfg.physics_hz
            * (
                deadline
                if deadline is not None
                else 3 + cfg.timeout_scale * world.length / cfg.reference_speed
            )
        )
        self.stride = cfg.physics_hz // cfg.policy_hz
        self.service = ceil(cfg.delay_ms * cfg.physics_hz / 1000)
        self.trigger = Trigger()
        self.map = LocalMap(self.pos)
        self.pending = self.outcome = self.last = None
        self.points = np.empty((0, 2))
        self.log = []
        self.boxes = [
            (
                float(lo[0] - cfg.radius),
                float(lo[1] - cfg.radius),
                float(hi[0] + cfg.radius),
                float(hi[1] + cfg.radius),
            )
            for lo, hi in world.boxes
            if lo[2] - cfg.radius <= self.pos[2] <= hi[2] + cfg.radius
        ]
        self.obs = self._receive()

    def fork(self):
        return deepcopy(self)

    def _receive(self):
        fresh = completed = False
        if self.pending is not None and self.tick >= self.trigger.due:
            capture, pos, yaw, end, hit, mask = self.pending
            self.pending = None
            completed = True
            if not mask:
                self.last = capture
                fresh = True
                left, up = np.meshgrid(self.camera.left, self.camera.up)
                c, s = cos(yaw), sin(yaw)
                dirs = np.stack((c - s * left, s + c * left, up), axis=-1)
                dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
                k = len(end) // 2
                self.points = pos[:2] + dirs[k, hit[k], :2] * end[k, hit[k], None]
                rows = slice(k, k + 1) if self.center_only else slice(None)
                self.map.fuse(
                    pos, dirs[rows].reshape(-1, 3), end[rows], hit[rows], self.cfg.near
                )
        hz = self.cfg.physics_hz
        return View(
            tuple(self.pos[:2]),
            self.velocity,
            tuple(self.world.goal[:2]),
            self.yaw,
            self.rate,
            -1 if self.last is None else (self.tick - self.last) / hz,
            self.pending is not None,
            fresh,
            completed,
            self.points.copy(),
            self.tick / hz,
        )

    def step(self, a, *, mask=False):
        if self.outcome:
            raise RuntimeError("terminal")
        if not np.isfinite([a.vx, a.vy, a.heading]).all():
            raise ValueError("nonfinite command")
        cfg = self.cfg
        due = self.trigger.step(
            self.tick, self.yaw, a.heading, self.rate, a.request, self.service
        )
        status = "skip" if not a.request else ("busy" if self.pending else "turn")
        if due is not None:
            assert self.pending is None
            end, hit = active_depth(cfg, self.world, self.pos, self.yaw)
            self.pending = (self.tick, self.pos.copy(), self.yaw, end, hit, mask)
            status = "capture"
        self.log.append((self.tick, status, due))
        err = angle_error(a.heading, self.yaw)
        rate = max(-cfg.max_yaw_rate, min(cfg.max_yaw_rate, err * cfg.policy_hz))
        self._advance(float(a.vx), float(a.vy), rate)
        self.obs = self._receive()
        return self.obs

    def _advance(self, tx, ty, rate):
        # Level, isotropic tracker. R(yaw) @ R(yaw).T cancels at every control tick.
        c = self.cfg
        scale = c.max_speed / max(c.max_speed, hypot(tx, ty))
        tx, ty = tx * scale, ty * scale
        x, y = map(float, self.pos[:2])
        vx, vy = self.velocity
        gx, gy = map(float, self.world.goal[:2])
        dt = 1 / c.physics_hz
        inner = c.physics_hz // c.control_hz
        xmin = ymin = c.radius
        xmax, ymax = map(float, self.world.size[:2] - c.radius)
        for k in range(self.stride):
            if k % inner == 0:
                ax, ay = (tx - vx) / c.tau, (ty - vy) / c.tau
                scale = c.max_accel / max(c.max_accel, hypot(ax, ay))
                ax, ay = ax * scale, ay * scale
            u, v = vx + ax * dt, vy + ay * dt
            scale = c.max_speed / max(c.max_speed, hypot(u, v))
            u, v = u * scale, v * scale
            dx, dy = 0.5 * (vx + u) * dt, 0.5 * (vy + v) * dt
            # Fast rejection only. Narrow phase uses the original swept cube.
            nx, ny = x + dx, y + dy
            f = 1.0
            if not (xmin < nx < xmax and ymin < ny < ymax) or any(
                not (
                    (x < left and nx < left)
                    or (x > r and nx > r)
                    or (y < b and ny < b)
                    or (y > t and ny > t)
                )
                for left, b, r, t in self.boxes
            ):
                p = np.array([x, y, self.pos[2]])
                f, self.outcome = self.world.sweep(p, p + [dx, dy, 0], c.radius)
            x, y = x + dx * f, y + dy * f
            vx, vy = vx + (u - vx) * f, vy + (v - vy) * f
            self.yaw += rate * dt * f
            self.tick += 1
            self.dwell = self.dwell + 1 if hypot(x - gx, y - gy) <= c.goal_radius else 0
            if not self.outcome and self.dwell >= ceil(c.physics_hz * c.dwell_s):
                self.outcome = "success"
            if not self.outcome and self.tick >= self.deadline:
                self.outcome = "timeout"
            if self.outcome:
                break
        self.pos[:2] = x, y
        self.velocity = vx, vy
        self.rate = rate
        self.map.move(self.pos)
