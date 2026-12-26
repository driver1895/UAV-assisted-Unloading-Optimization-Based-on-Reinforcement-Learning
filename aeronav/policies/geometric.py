"""B0: online mid-plane obstacle mapping, A* and short velocity rollouts."""

import heapq
import math
import numpy as np
from ..env.sensors import Camera, rotation
from ..env.sim import limit


def path_to_goal(start, blocked):
    """Truncated A* on the observed grid. Unknown space is optimistic."""
    moves = ((1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 0), (-1, 1), (-1, -1))
    parent = {start: None}
    cost = {start: 0.0}
    queue = [(0.0, 0.0, start)]
    end = None
    while queue and len(parent) < 5000:
        _, g, node = heapq.heappop(queue)
        if cost[node] < g:
            continue
        if node == (0, 0):
            end = node
            break
        x, y = node
        for dx, dy in moves:
            nxt = x + dx, y + dy
            if nxt in blocked:
                continue
            if dx and dy and ((x + dx, y) in blocked or (x, y + dy) in blocked):
                continue
            value = g + (math.sqrt(2) if dx and dy else 1.0)
            if value < cost.get(nxt, math.inf):
                cost[nxt] = value
                parent[nxt] = node
                heapq.heappush(queue, (value + 1.05 * math.hypot(*nxt), value, nxt))
    result = []
    while end is not None:
        result.append(end)
        end = parent[end]
    return result[::-1]


class Geometric:
    """Fixed yaw and level travel. Map coordinates relative to the final goal."""

    cell = 0.2

    def __init__(self, cfg):
        self.cfg = cfg
        self.left = Camera(cfg).left
        self.blocked = set()
        self.hard = set()
        self.path = []
        self.calls = 0
        self.radius = cfg.radius + 0.36
        n = math.ceil(self.radius / self.cell)
        self.offsets = [(i, j) for i in range(-n, n + 1) for j in range(-n, n + 1)]
        self.inner = [
            (i, j)
            for i, j in self.offsets
            if max(abs(i), abs(j)) <= math.ceil(cfg.radius / self.cell)
        ]
        self.last = np.zeros(2)

    def project(self, o, pos):
        row = self.cfg.height // 2
        z, visible = o.depth[row], o.valid[row]
        points = np.stack([z, z * self.left, np.zeros_like(z)], axis=1)
        points = (points[visible] - o.displacement) @ rotation(o.delta_yaw)
        cells = np.rint((pos + points[:, :2]) / self.cell).astype(int)
        for x, y in set(map(tuple, cells.tolist())):
            self.blocked.update((x + i, y + j) for i, j in self.offsets)
            self.hard.update((x + i, y + j) for i, j in self.inner)

    def act(self, o):
        c = self.cfg
        if o.age < 0:
            return np.zeros(4)
        pos = -o.goal[:2]
        if o.fresh:
            self.project(o, pos)
        start = tuple(np.rint(pos / self.cell).astype(int).tolist())
        if not len(self.path) or self.calls % 4 == 0:
            self.path = path_to_goal(start, self.blocked)
            if not self.path:
                self.path = path_to_goal(start, self.hard)
        self.calls += 1
        if not len(self.path):
            return np.zeros(4)
        path = np.asarray(self.path) * self.cell
        near = np.linalg.norm(path - pos, axis=1).argmin()
        waypoint = path[min(len(path) - 1, near + 5)]
        direction = waypoint - pos
        speed = min(c.max_speed, np.linalg.norm(pos) * 1.8)
        desired = direction / max(1e-8, np.linalg.norm(direction)) * speed
        # Anticipate lateral motion to reduce corner cutting.
        if speed < 1e-8:
            return np.zeros(4)
        target = limit(desired + 0.45 * (desired - o.velocity[:2]), speed)
        bend = path[min(len(path) - 1, near + 2)] - pos
        corner = limit(3 * bend, 0.7 * speed)
        candidates = np.array(
            [target, 0.65 * target, 0.3 * target, corner, np.zeros(2)]
        )
        loc = np.tile(pos, (len(candidates), 1))
        vel = np.tile(o.velocity[:2], (len(candidates), 1))
        hit = np.zeros(len(candidates), bool)
        for _ in range(7):
            acc = (candidates - vel) / c.tau
            acc *= (c.max_accel / np.maximum(c.max_accel, np.linalg.norm(acc, axis=1)))[
                :, None
            ]
            loc += 0.1 * vel + 0.005 * acc
            vel += 0.1 * acc
            hit |= [
                tuple(x) in self.hard
                for x in np.rint(loc / self.cell).astype(int).tolist()
            ]
        score = (
            np.linalg.norm(candidates - target, axis=1)
            + 0.04 * np.linalg.norm(candidates - self.last, axis=1)
            + hit * 5
        )
        self.last = candidates[score.argmin()]
        return np.r_[self.last, 0.0, 0.0]
