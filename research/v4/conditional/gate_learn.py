"""Exact expectations for two PPO decision events, with a shared first-contact auxiliary task."""

from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .cost import severity
from .gate_io import design
from .gates import COUNT
from .spec import WEIGHT, ALPHA


def labels(a):
    # [N, 1+A, A] local first-contact outcomes. Rows after state 0
    # correspond to distinct observed second states reached under each first action.
    y = np.where(a["match"], a["target"], -1)
    return np.concatenate((y[:, None, :, 0, 0], y[:, :, :, 1]), axis=1).astype(np.int64)


def features(a):
    packet = np.concatenate((a["x1"][:, None], a["x2"]), axis=1)
    slots = (np.arange(COUNT + 1) > 0).astype(int)
    valid = np.column_stack([a["t1"], a["t2"]]) >= 0
    g = np.broadcast_to(slots, valid.shape)
    rows = packet[valid]
    z = np.concatenate(
        [
            design(rows[k], g[valid][k])
            for k in np.array_split(
                np.arange(len(rows)), max(1, (len(rows) + 2047) // 2048)
            )
        ]
    )
    full = np.zeros((*valid.shape, z.shape[1]), dtype=np.float32)
    full[valid] = z
    return full, valid


def distributions(logits, reached):
    p = torch.softmax(logits, dim=-1)
    fixed = torch.zeros_like(p)
    fixed[..., 0] = 1.0
    return torch.where(reached[..., None], p, fixed)


def probabilities(p):
    return p[:, 0, :, None] * p[:, 1:, :]


def advantages(p, utility):
    """Exact V and Q over all leaves, retaining the policy-dependent reach of gate two."""
    initial, late = p[:, 0], p[:, 1:]
    q = (late * utility).sum(-1)
    v = (initial * q).sum(-1)
    adv = torch.cat(((q - v[:, None])[:, None], utility - q[:, :, None]), dim=1)
    reach = torch.cat((torch.ones_like(initial[:, :1]), initial), dim=1)
    return v, adv, reach


def quantile(cost, probs):
    values, order = torch.sort(cost.flatten())
    weight = probs.flatten()[order].double()
    index = torch.searchsorted(weight.cumsum(0), weight.sum() * (1.0 - ALPHA))
    return values[index.clamp(max=len(values) - 1)]


def ppo_loss(logits, prior, advs, reach, valid):
    # Sum over actions and on-policy state occupancies. Unobserved decisions
    # are deterministic no-ops and contribute neither entropy nor policy loss.
    logp = logits.log_softmax(-1)
    delta = logp - prior.clamp_min(1.0e-15).log()
    ratio = delta.exp()
    w = (reach * valid).unsqueeze(-1) * prior
    reward = torch.minimum(ratio * advs, ratio.clamp(0.8, 1.2) * advs)
    loss = -(w * reward).sum() / len(valid)
    kl = -(w * delta).sum() / len(valid)
    entropy = -((reach * valid) * (logp * logp.exp()).sum(-1)).sum() / len(valid)
    return loss, kl, entropy


def auxiliary(pred, label):
    logits = pred.reshape(*label.shape, 6)
    ok = label >= 0
    if not ok.any():
        return logits.sum() * 0.0
    pred = logits[ok]
    target = label[ok]
    cdf = pred.softmax(-1)[:, :5].cumsum(1)
    truth = (target[:, None] <= torch.arange(5, device=pred.device)).float()
    return F.cross_entropy(pred, target) + (cdf - truth).square().mean()


def build(dim, seed):
    torch.manual_seed(49171 + seed)
    model = nn.Sequential(
        nn.Linear(dim, 96),
        nn.SiLU(),
        nn.Linear(96, 64),
        nn.SiLU(),
        nn.Linear(64, COUNT * 7),
    )
    with torch.no_grad():
        model[-1].weight[:COUNT] *= 0.08
        model[-1].bias[:COUNT].zero_()
        model[-1].bias[0] = 1.4
    return model


def export(net, mu, sd):
    params = dict(mu=mu, sd=sd)
    for i, layer in enumerate(net[::2]):
        params["w" + str(i)] = layer.weight.detach().cpu().numpy().T.copy()
        params["b" + str(i)] = layer.bias.detach().cpu().numpy().copy()
    return params


@dataclass
class TreeData:
    x: torch.Tensor
    valid: torch.Tensor
    y: torch.Tensor
    success: torch.Tensor
    cost: torch.Tensor
    mu: np.ndarray
    sd: np.ndarray


def prepare(a, device="cpu"):
    x, valid = features(a)
    mu = np.mean(x[valid], axis=0, dtype=float).astype("f")
    sd = np.std(x[valid], axis=0, dtype=float).clip(0.02).astype("f")
    y = labels(a)
    if ((y >= 0) & ~valid[..., None]).any():
        raise ValueError("label without action opportunity")
    cost = severity(a["status"], a["speed"])
    normalized = ((x - mu) / sd).clip(-5.0, 5.0)
    values = [normalized, valid, y, (a["status"] == 1).astype("f"), cost.astype("f")]
    return TreeData(*(torch.as_tensor(v, device=device) for v in values), mu, sd)


@torch.no_grad()
def policy(net, t):
    logits = torch.cat([net(x)[..., :COUNT] for x in t.x.split(512)])
    return distributions(logits, t.valid)


def update(model, opt, t, order, weight=None):
    p = policy(model, t)
    probs = probabilities(p)
    expectation = (probs * t.success).sum() / len(t.x)
    eta = quantile(t.cost, probs)
    penalized = (1 - WEIGHT) * t.cost + WEIGHT * (
        eta + torch.relu(t.cost - eta) / ALPHA
    )
    utility = (
        t.success if weight is None else (1 + weight) * t.success - 0.8 * penalized
    )
    _, adv, reach = advantages(p, utility)
    scale = (
        (((p * adv.square()).sum(-1) * reach * t.valid).sum() / len(t.x))
        .sqrt()
        .clamp_min(0.03)
    )
    adv = adv / scale
    applied = 0
    for k in order:
        z = model(t.x[k])
        pg, kl, entropy = ppo_loss(z[..., :COUNT], p[k], adv[k], reach[k], t.valid[k])
        if not torch.isfinite(kl):
            raise ValueError("invalid gate policy divergence")
        if kl.item() > 0.03:
            break
        aux = auxiliary(z[..., COUNT:], t.y[k])
        objective = pg + 0.18 * aux - 0.004 * entropy
        opt.zero_grad(set_to_none=True)
        objective.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 0.7, error_if_nonfinite=True)
        opt.step()
        applied += 1
    if not applied:
        raise RuntimeError("no valid PPO update")
    return dict(
        success=expectation.item(),
        risk=((probs * penalized).sum() / len(t.x)).item(),
        eta=eta.item(),
        multiplier=0.0 if weight is None else weight,
        kl=kl.item(),
        ce=aux.item(),
        objective=objective.item(),
        batches=applied,
    )
