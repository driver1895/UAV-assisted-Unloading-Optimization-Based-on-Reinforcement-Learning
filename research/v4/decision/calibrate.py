"""Cross-policy calibration and strictly delayed prequential prediction."""

from collections import deque
import json
from pathlib import Path
import numpy as np
from ..conditional.spec import store
from ..window.score import write
from ..joint.online import Filter
from ..joint.reliability import score
from .stream import read, OUT
from .spec import ROOT, sha
from .options import FEATURES
from .freeze import LOCK as CONTROL, check

LOCK = OUT / "calibration.json"
WIN = (32, 64, 128)
EXPERTS = ("static", "filter", "constant", "recent32", "recent64", "recent128")
BATCH = 16


def logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p) - np.log1p(-p)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def features(x, raw, action, spread, gap):
    hot = np.eye(9)[np.maximum(0, action)]
    names = (
        "budget",
        "remaining",
        "dist",
        "vx",
        "delay",
        "capture_age",
        "count_y",
        "count_z",
        "scale_y",
        "scale_z",
    )
    obs = x[..., [FEATURES.index(name) for name in names]]
    other = np.abs(
        x[
            ...,
            [
                FEATURES.index(name)
                for name in (
                    "offset_y",
                    "offset_z",
                    "delta_y",
                    "delta_z",
                    "innovation_y",
                    "innovation_z",
                )
            ],
        ]
    )
    return np.concatenate(
        [np.stack([logit(raw), spread, gap], axis=-1), obs, other, hot], axis=-1
    )


def matrix(a):
    return features(*[a[k] for k in ("x", "raw", "action", "spread", "gap")])


def fit(x, y, lam):
    mu = x.mean(0)
    sd = x.std(0).clip(0.01)
    q = np.column_stack([np.ones(len(x)), ((x - mu) / sd).clip(-5, 5)])
    prior = np.zeros(q.shape[1])
    prior[0], prior[1] = mu[0], sd[0]
    beta = prior.copy()
    ridge = np.diag([1.0, *([lam] * len(mu))])
    for _ in range(20):
        p = sigmoid(q @ beta)
        grad = q.T @ (p - y) + ridge @ (beta - prior)
        h = (q.T * (p * (1 - p))) @ q + ridge
        diff = np.linalg.solve(h, grad)
        beta -= diff
        if np.linalg.norm(diff) < 1e-8:
            break
    return dict(mu=mu.tolist(), sd=sd.tolist(), beta=beta.tolist())


def predict(x, m):
    b = np.asarray(m["beta"])
    return sigmoid(
        b[0] + ((x[..., : len(b) - 1] - m["mu"]) / m["sd"]).clip(-5, 5) @ b[1:]
    )


def static(a, cfg):
    if cfg["model"] is None:
        return a["raw"].copy()
    x = matrix(a)
    return np.stack([predict(x[..., g, :], m) for g, m in enumerate(cfg["model"])], -1)


def labels(a):
    return np.where(a["when"] >= 0, (a["status"] != 1)[..., None], -1).astype(np.int8)


class Adaptive:
    """No access to change points. Accumulate completed missions in batches of 16."""

    def __init__(self, rate, retention):
        self.f = Filter()
        self.rate = rate
        self.retention = retention
        self.w = np.full(len(EXPERTS), 1 / len(EXPERTS))
        self.history = deque(maxlen=max(WIN) // BATCH)
        self.offset = np.zeros((len(WIN), 2))

    def experts(self, p, g):
        p = np.asarray(p, dtype=float)
        g = np.asarray(g, dtype=int)
        if (
            p.shape != g.shape
            or not np.isin(g, (0, 1)).all()
            or not (np.isfinite(p) & (p >= 0) & (p <= 1)).all()
        ):
            raise ValueError("invalid risk input")
        f = self.f.predict(p.ravel(), g.ravel()).reshape(p.shape)
        return np.stack(
            (p, f, (f + p) * 0.5, *[sigmoid(logit(p) + z[g]) for z in self.offset]),
            axis=-1,
        )

    def finish(self, p, y, forecasts):
        if (
            p.shape != (BATCH, 2)
            or p.shape != y.shape
            or not np.isin(y, (-1, 0, 1)).all()
        ):
            raise ValueError("completed batch required")
        k = y >= 0
        g = np.nonzero(k)[1]
        self.f.finish(p[k], g, y[k])
        # A flight with two gate decisions has one terminal result.
        # Each contributes half the loss to the expert update.
        n = k.sum(1).clip(1)[:, None]
        ll = np.log(np.where(y[..., None] == 1, forecasts, 1 - forecasts).clip(1e-7))
        ll = np.where(k[..., None], ll / n[..., None], 0).sum((0, 1))
        weight = self.retention * np.log(self.w) + self.rate * ll
        prob = np.exp(weight - weight.max())
        self.w = 0.97 * prob / prob.sum() + 0.03 / len(prob)
        self.history.append(((k * (y - p)).sum(0), (k * p * (1 - p)).sum(0)))
        z = np.asarray(self.history)
        for i, w in enumerate(WIN):
            num, den = z[-(w // BATCH) :].sum(0)
            self.offset[i] = (num / (den + 3.0)).clip(-1.6, 1.6)


def replay(p, y, rate, retention):
    if p.shape != y.shape or p.ndim != 3 or p.shape[2] != 2 or p.shape[1] % BATCH:
        raise ValueError("ordered sessions and whole batches required")
    result = np.empty(p.shape + (len(EXPERTS) + 1,))
    g = np.broadcast_to(np.arange(2), (BATCH, 2))
    weights = []
    for i in range(len(p)):
        state = Adaptive(rate, retention)
        for t in range(0, p.shape[1], BATCH):
            index = (i, slice(t, t + BATCH))
            b = state.experts(p[index], g)
            result[index] = np.concatenate([b, (b @ state.w)[..., None]], axis=-1)
            weights.append(state.w.copy())
            state.finish(p[index], y[index], b)
    names = EXPERTS + ("adaptive",)
    return {name: result[..., j] for j, name in enumerate(names)}, np.asarray(weights)


def tag():
    return {
        k.name: sha(k)
        for k in (
            Path(__file__),
            OUT / "fit.npz",
            OUT / "dev.npz",
            CONTROL,
            ROOT / "probability.md",
            OUT / "selection.csv",
        )
    }


def verify_calibration():
    check()
    cfg = json.loads(LOCK.read_text(encoding="utf8"))
    if cfg["tag"] != tag():
        raise ValueError("changed risk calibration")
    return cfg


def main():
    if LOCK.exists():
        raise FileExistsError("calibration already frozen")
    check()
    a, b = read("fit"), read("dev")
    x = matrix(a)
    y, t = labels(a), labels(b)
    valid = t >= 0
    rows = []
    candidates = []
    for kind, width, reg in [
        ("raw", 0, 0),
        ("platt", 1, 1),
        ("context", 28, 25),
        ("ridge", 28, 200),
        ("shrink", 28, 800),
    ]:
        m = []
        for g in range(2):
            k = y[..., g] >= 0
            if width:
                m.append(fit(x[..., g, :width][k], y[..., g][k], reg))
        cfg = dict(name=kind, model=m or None)
        q = static(b, cfg)
        row = score(q[valid], t[valid])
        rows.append(dict(method=kind, **row))
        candidates.append((row["brier"], cfg))
    cfg = min(candidates, key=lambda a: a[0])[1]
    q = static(b, cfg)
    grid = []
    for rate in (0.25, 1.0, 2.0):
        for retention in (0.8, 0.97):
            p, w = replay(q, t, rate, retention)
            row = score(p["adaptive"][valid], t[valid])
            rows.append(dict(method="adaptive", rate=rate, retention=retention, **row))
            grid.append((row["brier"], rate, retention))
    _, rate, retention = min(grid)
    write("selection.csv", rows, OUT)
    store(LOCK, dict(**cfg, rate=rate, retention=retention, tag=tag()))
    print("calibration", verify_calibration()["name"], rate, retention)


if __name__ == "__main__":
    main()
