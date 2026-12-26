"""Track moving apertures from delivered depth. No scene IDs, layout or true velocities."""

from dataclasses import dataclass
import numpy as np
from .scene import CFG, GOAL, HZ
from .passage import SAME_PLANE, accept


@dataclass(frozen=True)
class Detections:
    plane: np.ndarray
    center: np.ndarray
    edges: np.ndarray
    support: np.ndarray


def detect(pos, dirs, end, hit, goal=GOAL, *, frontend="legacy"):
    """Find a dominant forward plane and transitions through its opening.

    Depth is radial. Fit in the exposure's world coordinates, including roll/pitch.
    Single visible edges use the nominal (not per-scene) half aperture.
    """
    n = len(pos)
    # Plane support in 1 cm bins. Wall returns have varying x, except the end wall.
    dx = end * dirs[:, :, 0]
    ok = hit & (dx > 0.7) & (dx + pos[:, 0:1] < goal[0])
    bins = np.rint(dx * 100).astype(np.int32)
    stride = int(CFG.far * 100) + 2
    offsets = bins + np.arange(n)[:, None] * stride
    counts = np.bincount(offsets[ok], minlength=n * stride).reshape(n, stride)
    dominant = counts.argmax(1)
    same = ok & (bins == dominant[:, None])
    support = same.sum(1)
    distance = (dx * same).sum(1) / np.maximum(support, 1)
    if frontend in ("plane", "support"):
        # Expand the peak into a forward-depth inlier band and re-estimate
        # its center. The band is shared by all scenes and all noise profiles.
        for _ in range(2):
            band = 0.03 + 0.01 * distance[:, None]
            same = ok & (abs(dx - distance[:, None]) <= band)
            support = same.sum(1)
            distance = (dx * same).sum(1) / np.maximum(support, 1)
        if frontend == "support":
            # Continuous, compactly supported inlier weights. The last hard
            # assignment can change at a single pixel under float32 drift.
            radius = 0.03 + 0.01 * distance[:, None]
            weight = (
                ok
                * np.maximum(0.0, 1.0 - ((dx - distance[:, None]) / radius) ** 2) ** 2
            )
            mass = weight.sum(1)
            distance = np.divide(
                (weight * dx).sum(1), mass, out=distance.copy(), where=mass > 1.0e-9
            )
            # Keep a dead band, so an ambiguous return votes for neither edge.
            same = ok & (
                abs(dx - distance[:, None]) <= 0.025 + 0.01 * distance[:, None]
            )
            support = same.sum(1)
    elif frontend not in ("legacy", "gap"):
        raise ValueError(f"unknown detector {frontend}")
    scale = distance[:, None] / np.maximum(dirs[:, :, 0], 1e-8)
    if frontend == "legacy":
        through = (end > scale + 0.001) & (scale > CFG.near)
    else:
        # A missing ray has end=0. Free space beyond range has end=far.
        # Never label the same return as both solid and through the opening.
        band = 0.03 + 0.01 * distance[:, None]
        if frontend == "support":
            band += 0.005
        through = (dx > distance[:, None] + band) & (scale > CFG.near) & ~same
    shape = (n, CFG.height, CFG.width)
    through = through.reshape(shape)
    if frontend == "support":
        # Keep only already visible through-rays with two neighbouring votes.
        # No imputation of missing ranges and no wrap across row boundaries.
        padded = np.pad(through.view(np.uint8), ((0, 0), (1, 1), (1, 1)))
        count = padded[:, :-2] + padded[:, 1:-1] + padded[:, 2:]
        count = count[:, :, :-2] + count[:, :, 1:-1] + count[:, :, 2:]
        through &= count >= 3
    same = same.reshape(shape)
    valid = (support >= 55) & (through.sum((1, 2)) >= 6)
    if frontend == "support":
        # Floor and two side-wall strips can jointly have large covariance.
        # Require actual neighbouring surface patches, not just global spread.
        patch = (
            same[:, :-1, :-1] & same[:, 1:, :-1] & same[:, :-1, 1:] & same[:, 1:, 1:]
        )
        valid &= patch.sum((1, 2)) >= 4
    centers = np.zeros((n, 2))
    quality = np.zeros((n, 2), np.int32)
    for j, (axis, half) in enumerate(((2, 1.115), (1, 0.85))):
        coord = (dirs[:, :, j + 1] * scale).reshape(shape)
        # Image columns and rows both run from positive to negative body axes.
        hi = [slice(None)] * 3
        lo = hi.copy()
        hi[axis] = slice(None, -1)
        lo[axis] = slice(1, None)
        i, k = tuple(hi), tuple(lo)
        mid = 0.5 * (coord[i] + coord[k])
        # Reject transitions across the orthogonal edge when roll skews a row.
        ext_hi = coord.max((1, 2), where=through, initial=-np.inf)
        ext_lo = coord.min((1, 2), where=through, initial=np.inf)
        tolerance = 0.06 * distance[:, None, None]
        high_mask = same[i] & through[k] & (mid >= ext_hi[:, None, None] - tolerance)
        low_mask = through[i] & same[k] & (mid <= ext_lo[:, None, None] + tolerance)
        nh = high_mask.sum((1, 2))
        nl = low_mask.sum((1, 2))
        high = (high_mask * mid).sum((1, 2)) / np.maximum(nh, 1)
        low = (low_mask * mid).sum((1, 2)) / np.maximum(nl, 1)
        narrow = (nh >= 2) & (nl >= 2) & (high - low < 1.5 * half)
        high_ok = (nh >= 2) & (~narrow | (nh > 2 * nl))
        low_ok = (nl >= 2) & (~narrow | (nl > 2 * nh))
        both = high_ok & low_ok
        center = np.where(
            both, (high + low) / 2, np.where(high_ok, high - half, low + half)
        )
        centers[:, j] = center + pos[:, j + 1]
        quality[:, j] = np.where(valid, high_ok.astype(int) + low_ok, 0)
    return Detections(pos[:, 0] + distance, centers, quality, support)


# A static hypothesis and a small bank of smooth motion hypotheses. The coefficients,
# weights and phase are estimated solely from measurements at the exposure timestamps.
OMEGA = np.array([0.0, 0.65, 1.0, 1.4])
PRIOR = np.array([[0.6, 0.0, 0.0]] + [[0.018, 0.44, 0.44]] * 3)
LOG_PRIOR = np.log([0.24, 0.24, 0.28, 0.24])


def basis(t):
    a = t[:, None] * OMEGA
    return np.stack([np.ones_like(a), np.cos(a), np.sin(a)], -1)


class Tracks:
    """One upcoming aperture per agent. Measurements stay timestamped at exposure."""

    def __init__(self, n):
        self.beta = np.zeros((n, 2, len(OMEGA), 3))
        self.P = np.tile((PRIOR[:, :, None] * np.eye(3)), (n, 2, 1, 1, 1))
        self.logp = np.tile(LOG_PRIOR, (n, 2, 1))
        self.x = np.full(n, -20.0)
        self.ordinal = np.zeros(n, np.int32)
        self.stamp = np.full(n, -1, np.int32)
        self.pos = np.tile(GOAL[1:], (n, 1))
        self.vel = np.zeros((n, 2))
        self.when = np.full((n, 2), -1, np.int32)
        self.quality = np.zeros((n, 2))
        self.count = np.zeros((n, 2), np.int32)

    def deliver(self, idx, capture, det, exposure_x=None):
        valid = det.edges.any(1)
        if exposure_x is not None:
            keep, advance = accept(
                self.ordinal[idx], self.x[idx], self.stamp[idx],
                capture, exposure_x, det.plane
            )
            valid &= keep
            self.ordinal[idx[valid & advance]] += 1
        k = idx[valid]
        if not len(k):
            return k
        self.stamp[k] = capture[valid]
        plane = det.plane[valid]
        new = abs(plane - self.x[k]) > SAME_PLANE
        reset = k[new]
        self.x[k] = plane
        self.beta[reset] = 0.0
        self.P[reset] = PRIOR[:, :, None] * np.eye(3)
        self.logp[reset] = LOG_PRIOR
        self.pos[reset] = GOAL[1:]
        self.vel[reset] = 0.0
        self.count[reset] = 0
        self.when[reset] = -1
        self.quality[reset] = 0.0
        t = capture[valid, None]
        edges = det.edges[valid]
        use = edges > 0
        prev = self.when[k]
        dt = np.maximum(1, t - prev) / HZ
        current = det.center[valid]
        velocity = (current - self.pos[k]) / dt
        velocity = velocity.clip(-1.65, 1.65)
        # No differentiation across two gates. Reduce the influence of short baselines.
        alpha = np.where(self.count[k] == 1, 1.0, np.minimum(1.0, dt / 0.48))
        smooth = self.vel[k] + alpha * (velocity - self.vel[k])
        self.vel[k] = np.where(use & (prev >= 0), smooth, self.vel[k])
        self.update_bank(k, capture[valid] / HZ, current, edges)
        self.pos[k] = np.where(use, current, self.pos[k])
        self.count[k] += use
        self.when[k] = np.where(use, t, prev)
        self.quality[k] = np.where(use, edges, self.quality[k])
        return k

    def update_bank(self, k, t, current, edges):
        h = basis(t)
        p = self.P[k]
        ph = np.einsum("namij,nmj->nami", p, h)
        var = (
            np.einsum("nami,nmi->nam", ph, h)
            + np.where(edges == 2, 0.042, 0.092)[:, :, None] ** 2
        )
        error = (current - GOAL[1:])[:, :, None] - np.einsum(
            "nami,nmi->nam", self.beta[k], h
        )
        obs = edges[:, :, None] > 0
        self.logp[k] -= 0.5 * obs * (np.log(var) + error**2 / var)
        gain = ph * (obs / var)[:, :, :, None]
        self.beta[k] += gain * error[:, :, :, None]
        self.P[k] -= gain[..., None] * ph[..., None, :]

    def forecast(self, seconds, available):
        h = basis(seconds)
        weight = np.exp(self.logp - self.logp.max(2, keepdims=True))
        weight /= weight.sum(2, keepdims=True)
        pred = np.einsum("nami,nmi->nam", self.beta, h)
        mean = (pred * weight).sum(2)
        slope = (
            self.beta[:, :, :, 2] * h[:, None, :, 1]
            - self.beta[:, :, :, 1] * h[:, None, :, 2]
        ) * OMEGA
        rate = (slope * weight).sum(2)
        var = np.einsum("nmi,namij,nmj->nam", h, self.P, h)
        var = (weight * (var + (pred - mean[:, :, None]) ** 2)).sum(2)
        return (
            GOAL[1:] + np.where(available, mean.clip(-1.28, 1.28), 0.0),
            np.where(available, rate.clip(-1.5, 1.5), 0.0),
            np.where(available, np.sqrt(np.maximum(var, 0)), 1.0),
        )

    def estimate(self, pose, tick):
        dist = self.x - pose[:, 0]
        known = (dist > -0.69) & (self.when >= 0).any(1)
        age = (tick[:, None] - self.when) / HZ
        # Bounded constant-velocity prediction at crossing. No oscillator parameters.
        eta = np.maximum(0.0, (dist + 0.16) / np.maximum(1.5, pose[:, 3]))
        lead = age + np.minimum(eta[:, None], 0.78)
        shift = self.vel * np.minimum(lead, 1.05)
        extrapolated = self.pos + shift
        available = known[:, None] & (self.when >= 0)
        target = np.where(available, extrapolated, GOAL[1:])
        target = GOAL[1:] + np.clip(target - GOAL[1:], -1.28, 1.28)
        return known, available, dist, age, eta, target
