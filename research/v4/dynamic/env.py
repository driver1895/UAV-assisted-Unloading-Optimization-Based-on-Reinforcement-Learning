"""Vectorized dynamic flight, 20 Hz control / 10 Hz decisions / 1-slot vision server."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
import numpy as np
from aeronav.env.sensors import Camera
from ..flight import rays
from . import backend
from .scene import CFG, GOAL, STRIDE, HZ, HORIZON, OUTCOMES, generate, boxes
from .spatial import voxelize, SHAPE
from .vision import Tracks, detect
from .passage import REPLAY

WAITS = np.array([0, 40, 80, 120, 180, 240], np.int32)
BODY = rays(Camera(CFG))
NPIX = len(BODY)


@dataclass(frozen=True)
class Observation:
    """Only this data reaches policies. No state of any unobserved object or future service."""

    xyz: np.ndarray
    vel: np.ndarray
    tilt: np.ndarray
    time: np.ndarray
    left: np.ndarray
    budget: np.ndarray
    delay: np.ndarray
    age: np.ndarray
    busy: np.ndarray
    elapsed: np.ndarray
    reservation: np.ndarray
    eligible: np.ndarray
    known: np.ndarray
    available: np.ndarray
    dist: np.ndarray
    track_age: np.ndarray
    eta: np.ndarray
    center: np.ndarray
    velocity: np.ndarray
    quality: np.ndarray
    count: np.ndarray
    linear: np.ndarray
    target: np.ndarray
    slope: np.ndarray
    sigma: np.ndarray
    fresh: np.ndarray
    active: np.ndarray
    volume: np.ndarray | None
    gate: np.ndarray
    origin_x: np.ndarray


class Fleet:
    frontend = "legacy"
    archived = False

    def __init__(self, cases, engine="auto", spatial=False):
        if not cases:
            raise ValueError("empty batch")
        self.cases = list(cases)
        self.engine = "native" if backend.use_native(engine) else "python"
        n = self.n = len(cases)
        self.frame, self.path, self.service = map(
            np.stack, zip(*(generate(c) for c in cases))
        )
        self.budget = np.array([c.budget for c in cases], np.int32)
        self.delay = np.array([c.delay / 1000 for c in cases])
        self.pose, self.ticks, self.status = backend.initial(n)
        self.origin_x = self.pose[:, 0].copy()
        self.track = Tracks(n)
        for k in (
            "stable",
            "spent",
            "completed",
            "work",
            "expired",
            "decisions",
            "service_ticks",
            "useful",
            "steps",
        ):
            setattr(self, k, np.zeros(n, np.int32))
        for k in ("reserved", "pending", "capture", "last", "last_due", "exhausted"):
            setattr(self, k, np.full(n, -1, np.int32))
        self.masked = np.zeros(n, bool)
        self.fresh = np.zeros(n, bool)
        self.fused = np.zeros(n, bool)
        self.pending_pose = np.zeros((n, 15))
        self.pending_end = np.zeros((n, NPIX))
        self.pending_hit = np.zeros((n, NPIX), bool)
        self.voxels = np.zeros((n, *SHAPE), np.uint8) if spatial else None
        self.latest_end = np.zeros_like(self.pending_end)
        self.latest_hit = np.zeros_like(self.pending_hit)
        self.latest_pose = np.zeros_like(self.pending_pose)
        self.actions = np.zeros((n, len(WAITS)), np.int32)
        self.passed = np.zeros(n, np.int32)
        self.min_clearance = np.full(n, np.inf)
        self.min_z = self.pose[:, 2].copy()
        self.max_z = self.min_z.copy()

    def take(self, idx):
        """Detached selection for branching. Index repetition makes independent duplicates."""
        idx = np.atleast_1d(np.asarray(idx, dtype=int))
        if idx.ndim != 1 or not len(idx):
            raise ValueError("empty or invalid selection")
        out = copy(self)
        out.cases = [self.cases[i] for i in idx]
        out.n = len(idx)
        out.track = copy(self.track)
        for src, dst in ((self, out), (self.track, out.track)):
            for k, v in vars(src).items():
                if isinstance(v, np.ndarray):
                    setattr(dst, k, v[idx])
        return out

    def _fresh_batch(self, cases):
        return Fleet(cases, self.engine, self.voxels is not None)

    def reset(self, idx, cases):
        """Reset selected lanes only. External recurrent policy history must be reset too."""
        idx = np.atleast_1d(np.asarray(idx, dtype=int))
        if (
            idx.ndim != 1
            or len(idx) != len(cases)
            or len(set(idx)) != len(idx)
            or (idx < 0).any()
            or (idx >= self.n).any()
        ):
            raise ValueError("invalid reset lanes")
        sub = self._fresh_batch(cases)
        for i, c in zip(idx, cases):
            self.cases[i] = c
        for src, dst in ((sub, self), (sub.track, self.track)):
            for k, v in vars(src).items():
                if isinstance(v, np.ndarray):
                    getattr(dst, k)[idx] = v

    def decision_tick(self):
        """Ordinary appointments use a 10 Hz wall clock, including the delivery tick."""
        return self.ticks % 20 == 0

    def observe(self):
        t = self.ticks
        active = self.status == 0
        busy = self.pending >= 0
        choose = (
            active
            & (self.spent > 0)
            & (self.spent < self.budget)
            & ~busy
            & (self.reserved < 0)
            & self.decision_tick()
        )
        known, have, dist, age, eta, target = self.track.estimate(self.pose, t)
        return Observation(
            self.pose[:, :3].copy(),
            self.pose[:, 3:6].copy(),
            self.pose[:, 12:14].copy(),
            t / HZ,
            self.budget - self.spent,
            self.budget.copy(),
            self.delay.copy(),
            np.where(self.last < 0, -1.0, (t - self.last) / HZ),
            busy,
            np.where(busy, (t - self.capture) / HZ, 0.0),
            np.where(self.reserved < 0, -1.0, (self.reserved - t) / HZ),
            choose,
            known,
            have,
            np.where(known, dist, 0.0),
            np.where(have, age, 0.0),
            np.where(known, eta, 0.0),
            np.where(have, self.track.pos, GOAL[1:]),
            np.where(have, self.track.vel, 0.0),
            np.where(have, self.track.quality, 0.0),
            np.where(have, self.track.count, 0),
            target,
            *self.track.forecast(t / HZ + eta, have),
            self.fresh.copy(),
            active,
            self.voxels[self.fresh] if self.voxels is not None else None,
            np.full(self.n, REPLAY, int) if self.archived else self.track.ordinal.copy(),
            self.origin_x.copy(),
        )

    def _capture(self, k, masked):
        t = self.ticks[k]
        p = self.pose[k]
        dirs = np.ascontiguousarray(
            BODY @ p[:, 6:15].reshape(-1, 3, 3).transpose(0, 2, 1)
        )
        solid = boxes(self.frame[k], self.path[k, t])
        end, hit = backend.render(p[:, :3].copy(), dirs, solid, self.engine)
        self.pending_pose[k] = p[:, :15]
        self.pending_end[k] = end
        self.pending_hit[k] = hit
        self.masked[k] = masked
        cost = self.service[k, t // STRIDE]
        self.pending[k] = t + cost
        self.capture[k] = t
        self.service_ticks[k] = cost
        self.spent[k] += 1
        self.exhausted[k] = np.where(self.spent[k] == self.budget[k], t, -1)
        self.reserved[k] = -1

    def _receive(self):
        done = (self.pending >= 0) & (self.ticks >= self.pending)
        self.completed += done
        self.last_due[done] = self.pending[done]
        self.pending[done] = -1
        self.fresh = done & ~self.masked
        self.fused.fill(False)
        k = np.flatnonzero(self.fresh)
        if len(k):
            p = self.pending_pose[k]
            dirs = BODY @ p[:, 6:15].reshape(-1, 3, 3).transpose(0, 2, 1)
            self.last[k] = self.capture[k]
            self.latest_end[k] = self.pending_end[k]
            self.latest_hit[k] = self.pending_hit[k]
            self.latest_pose[k] = p
            det = detect(
                p[:, :3],
                dirs,
                self.pending_end[k],
                self.pending_hit[k],
                frontend=self.frontend,
            )
            if self.voxels is not None:
                self.voxels[k] = voxelize(
                    dirs, self.pending_end[k], self.pending_hit[k]
                )
            accepted = self.track.deliver(
                k, self.capture[k], det, None if self.archived else p[:, 0]
            )
            self.fused[accepted] = True
            self.useful += self.fused
        return done

    def ready(self):
        return (abs(self.pose[:, 18]) <= np.deg2rad(2)) & (abs(self.pose[:, 19]) <= 0.1)

    def _advance(self, motion, centers):
        backend.advance(
            self.pose, self.ticks, self.status, motion, self.frame, centers, self.engine
        )

    def step(self, cmd, slots, *, force=None, mask=None):
        """Slots are -1 off decision ticks. Force = -1 normal, 0 lock, 1 request now."""
        t = self.ticks.copy()
        live = self.status == 0
        if not live.any():
            raise RuntimeError("all lanes are terminal")
        if (
            cmd.shape != (self.n, 3)
            or not np.isfinite(cmd).all()
            or slots.shape != (self.n,)
            or slots.dtype.kind != "i"
        ):
            raise ValueError("invalid batched action")
        if force is None:
            force = np.full(self.n, -1)
        if mask is None:
            mask = np.zeros(self.n, bool)
        if (
            force.shape != (self.n,)
            or mask.shape != (self.n,)
            or not np.isin(force, [-1, 0, 1]).all()
        ):
            raise ValueError("invalid intervention")
        eligible = (
            live
            & (self.spent > 0)
            & (self.spent < self.budget)
            & (self.pending < 0)
            & (self.reserved < 0)
            & self.decision_tick()
            & (force < 0)
        )
        if (
            np.any(eligible != (slots >= 0))
            or (slots >= len(WAITS)).any()
            or (slots < -1).any()
        ):
            raise ValueError("invalid scheduling mask")
        k = np.flatnonzero(eligible)
        self.reserved[k] = t[k] + WAITS[slots[k]]
        self.actions[k, slots[k]] += 1
        self.decisions += eligible
        self.stable = np.where(
            live, np.where(self.ready(), self.stable + 1, 0), self.stable
        )
        due = ((self.reserved >= 0) & (t >= self.reserved)) | (self.spent == 0)
        request = live & np.where(force >= 0, force == 1, due)
        shot = (
            request
            & (self.pending < 0)
            & (self.stable >= 2)
            & (self.spent < self.budget)
        )
        k = np.flatnonzero(shot)
        if len(k):
            self._capture(k, mask[k])
        expire = live & (self.reserved >= 0) & (t >= self.reserved + 40)
        self.reserved[expire] = -1
        self.expired += expire
        motion = np.zeros((self.n, 4))
        motion[:, :3] = cmd
        centers = self.path[
            np.arange(self.n)[:, None], t[:, None] + np.arange(STRIDE + 1)
        ]
        self._advance(motion, centers)
        self.work += np.maximum(0, np.minimum(self.pending, self.ticks) - t)
        self.steps += live
        delivered = self._receive()
        # Evaluation-only quantities, not part of Observation.
        self.min_z = np.minimum(self.min_z, self.pose[:, 2])
        self.max_z = np.maximum(self.max_z, self.pose[:, 2])
        x = self.pose[:, 0:1]
        self.passed = (x > self.frame[:, :, 0] + self.frame[:, :, 1] + CFG.radius).sum(
            1
        )
        current = self.path[np.arange(self.n), self.ticks]
        overlap = (x >= self.frame[:, :, 0] - CFG.radius) & (
            x <= self.frame[:, :, 0] + self.frame[:, :, 1] + CFG.radius
        )
        gaps = (
            self.frame[:, :, 2:] - CFG.radius - abs(self.pose[:, None, 1:3] - current)
        ).min(2)
        self.min_clearance = np.minimum(
            self.min_clearance, np.where(overlap, gaps, np.inf).min(1)
        )
        return shot, delivered

    def metrics(self):
        rows = []
        for i, c in enumerate(self.cases):
            outcome = OUTCOMES[self.status[i]]
            if outcome == "live":
                raise RuntimeError("unfinished episode")
            budget = c.budget
            elapsed = self.ticks[i] / HZ
            if (
                not 0 <= self.useful[i] <= self.completed[i] <= self.spent[i] <= budget
                or self.work[i] > self.ticks[i]
            ):
                raise RuntimeError("invalid camera accounting")
            rows.append(
                dict(
                    uid=c.uid,
                    seed=c.seed,
                    family=c.family,
                    delay=c.delay,
                    budget=budget,
                    jitter=c.jitter,
                    outcome=outcome,
                    success=int(outcome == "success"),
                    unsafe=int(outcome in ("collision", "boundary")),
                    seconds=elapsed,
                    cost=elapsed if outcome == "success" else HORIZON / HZ,
                    steps=self.steps[i],
                    passed=self.passed[i],
                    shots=self.spent[i],
                    delivered=self.completed[i],
                    useful=self.useful[i],
                    busy=self.work[i] / HZ,
                    exhausted=self.exhausted[i] / HZ
                    if self.exhausted[i] >= 0
                    else None,
                    expired=self.expired[i],
                    zmin=self.min_z[i],
                    zmax=self.max_z[i],
                    sampled_clearance=self.min_clearance[i]
                    if np.isfinite(self.min_clearance[i])
                    else None,
                    **{
                        f"wait_{v * 5}": self.actions[i, j] for j, v in enumerate(WAITS)
                    },
                )
            )
        return rows
