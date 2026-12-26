"""Small ridge-regularized multinomial calibrator. Equal outcome is the reference."""

import numpy as np


def odds(p):
    a = np.asarray(p, float)
    if (
        a.shape[-1] != 2
        or not np.isfinite(a).all()
        or np.any(a < 0)
        or np.any(a.sum(-1) > 1.000001)
    ):
        raise ValueError("invalid event probabilities")
    return np.log(a.clip(1e-7)) - np.log((1 - a.sum(-1, keepdims=True)).clip(1e-7))


def normalize(z):
    shift = np.maximum(0, z.max(axis=1))
    exp = np.exp(z - shift[:, None])
    denominator = np.exp(-shift) + exp.sum(axis=1)
    return exp / denominator[:, None], shift + np.log(denominator)


def fit(x, y, per_layout=1, ridge=10.0):
    """Two free logits with unpenalized intercepts, minimizing sum of per-flight losses."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if (
        x.ndim != 2
        or y.shape != (len(x), 2)
        or not np.isfinite(x).all()
        or not np.isin(y, [0, 1]).all()
        or (y.sum(1) > 1).any()
        or per_layout <= 0
        or len(x) % per_layout
        or ridge <= 0
    ):
        raise ValueError("invalid calibration design")
    mean = x.mean(0)
    sd = x.std(0).clip(1e-3)
    design = np.column_stack((np.ones(len(x)), ((x - mean) / sd).clip(-6, 6)))
    width = design.shape[1]
    reg = np.ones((2, width)) * (ridge * per_layout)
    reg[:, 0] = 0
    freq = y.sum(0)
    if np.min(freq) <= 0 or freq.sum() >= len(x):
        raise ValueError("each event class must be observed")
    w = np.zeros_like(reg)
    w[:, 0] = np.log(freq / (len(x) - freq.sum()))

    def evaluate(coef):
        z = design @ coef.T
        p, norm = normalize(z)
        objective = norm.sum() - (z * y).sum() + 0.5 * (reg * coef**2).sum()
        return objective, p

    for _ in range(50):
        value, p = evaluate(w)
        grad = (p - y).T @ design + reg * w
        if abs(grad).max() / len(x) < 1e-9:
            break
        a, b = p.T

        def gram(scale):
            return (design.T * scale) @ design

        off = gram(-a * b)
        hess = np.block([[gram(a * (1 - a)), off], [off.T, gram(b * (1 - b))]])
        hess += np.diag(reg.ravel())
        step = np.linalg.solve(hess, grad.ravel()).reshape(w.shape)
        eta = 1.0
        while evaluate(w - eta * step)[0] > value + 1e-10:
            eta *= 0.5
            if eta < 1e-7:
                raise ArithmeticError("calibration line search failed")
        w -= eta * step
        if abs(eta * step).max() < 1e-10:
            break
    else:
        raise ArithmeticError("calibration did not converge")
    return dict(mean=mean.tolist(), sd=sd.tolist(), w=w.tolist(), ridge=ridge)


def apply(model, x):
    """Fixed accumulation order, independent of online batch size."""
    mean, sd, w = [np.array(model[k]) for k in ("mean", "sd", "w")]
    x = np.asarray(x, float)
    z = ((x.reshape(-1, len(mean)) - mean) / sd).clip(-6, 6)
    logits = w[:, 0] + np.einsum("ij,kj->ik", z, w[:, 1:], optimize=False)
    p = normalize(logits)[0]
    if not np.isfinite(p).all():
        raise ValueError("invalid calibrated probability")
    return p.reshape(*x.shape[:-1], 2)
