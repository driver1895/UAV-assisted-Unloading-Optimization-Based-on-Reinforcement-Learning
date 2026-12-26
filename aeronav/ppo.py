"""Small single-environment PPO reference. Independent truncated rollouts per update."""

from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from .env.sim import Sim
from .env.world import SCENES
from .evaluate import provenance


def encode(o, cfg):
    """Only exposed observation fields. Never pass step info to the model."""
    image = np.stack([o.depth / cfg.far, o.valid]).astype(np.float32)
    state = np.r_[
        o.goal / 25,
        o.velocity / cfg.max_speed,
        o.previous,
        o.displacement,
        o.delta_yaw,
        o.age,
        float(o.fresh),
    ].astype(np.float32)
    return image, state


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision = nn.Sequential(
            nn.Conv2d(2, 8, 5, stride=3, padding=2),
            nn.ReLU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 4)),
            nn.Flatten(),
            nn.Linear(16 * 12, 128),
            nn.ReLU(),
        )
        self.proprio = nn.Sequential(nn.Linear(16, 64), nn.Tanh())
        self.memory = nn.GRU(192, 128)
        self.actor = nn.Linear(128, 4)
        self.value = nn.Linear(128, 1)
        self.log_std = nn.Parameter(torch.full((4,), -0.5))

    def forward(self, image, state, hidden=None, starts=(0,)):
        """One trajectory in time order. Reset recurrent memory at episode boundaries."""
        features = torch.cat([self.vision(image), self.proprio(state)], dim=1)
        chunks = []
        for i, start in enumerate(starts):
            end = starts[i + 1] if i + 1 < len(starts) else len(features)
            out, hidden = self.memory(features[start:end], hidden if i == 0 else None)
            chunks.append(out)
        feat = torch.cat(chunks)
        return (
            Normal(self.actor(feat), self.log_std.clamp(-4, 1).exp()),
            self.value(feat).squeeze(-1),
            hidden,
        )


def gae(reward, done, values, gamma=0.99, lam=0.95):
    """values has one extra bootstrap element for a nonterminal rollout cut."""
    adv = np.empty(len(reward), dtype=np.float32)
    acc = 0.0
    for t in reversed(range(len(reward))):
        discount = gamma * (1.0 - float(done[t]))
        delta = reward[t] + discount * values[t + 1] - values[t]
        acc = delta + discount * lam * acc
        adv[t] = acc
    return adv


@torch.no_grad()
def rollout(net, cfg, device, seed, steps):
    env = Sim(cfg)
    rng = np.random.default_rng(seed)

    def reset():
        return env.reset(str(rng.choice(SCENES)), int(rng.integers(2**31)))

    obs = reset()
    hidden, starts = None, [0]
    images, states, actions, logp, rewards, dones, values = [], [], [], [], [], [], []
    for t in range(steps + 1):
        image, state = encode(obs, cfg)
        dist, value, hidden = net(
            torch.as_tensor(image[None], device=device),
            torch.as_tensor(state[None], device=device),
            hidden,
        )
        values.append(value.item())
        if t == steps:
            break
        raw = dist.sample()
        # PPO ratios are computed in latent space, before deterministic actuator limits.
        cmd = raw[0].tanh().cpu().numpy() * np.array(
            [cfg.max_speed] * 3 + [cfg.max_yaw_rate]
        )
        obs, reward, done, _ = env.step(cmd)
        images.append(image)
        states.append(state)
        actions.append(raw[0])
        logp.append(dist.log_prob(raw).sum())
        rewards.append(reward)
        dones.append(done)
        if done:
            obs = reset()
            hidden = None
            if t + 1 < steps:
                starts.append(t + 1)
    adv = gae(rewards, dones, values)
    ret = adv + np.asarray(values[:-1], dtype=np.float32)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    def tensor(x):
        return torch.as_tensor(np.asarray(x), device=device)

    return (
        tensor(images),
        tensor(states),
        torch.stack(actions),
        torch.stack(logp),
        tensor(adv),
        tensor(ret),
        starts,
    ), sum(rewards)


def update(model, optimizer, batch):
    images, states, action, old_logp, adv, ret, starts = batch
    for _ in range(4):
        dist, v, _ = model(images, states, starts=starts)
        ratio = (dist.log_prob(action).sum(-1) - old_logp).exp()
        policy = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
        critic = (ret - v).square().mean()
        loss = policy + 0.5 * critic - 0.01 * dist.entropy().sum(-1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(
            model.parameters(), 0.5, error_if_nonfinite=True
        )
        optimizer.step()
    return dict(loss=loss.item(), value_mse=critic.item(), grad_norm=grad.item())


def train_ppo(cfg, args):
    if args.steps < 2 or args.updates < 1 or args.seed < 0:
        raise ValueError("Need at least 2 steps, 1 update and nonnegative seed")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = ActorCritic().to(device)
    optim = torch.optim.Adam(model.parameters(), lr=3e-4)
    spec = dict(
        architecture="cnn-gru-v1",
        config=asdict(cfg),
        seed=args.seed,
        steps=args.steps,
        device=args.device,
    )
    start = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        if ckpt["spec"] != spec:
            raise ValueError(
                "Resume requires the same config, device, seed and rollout size"
            )
        model.load_state_dict(ckpt["model"])
        optim.load_state_dict(ckpt["optim"])
        start = ckpt["completed"]
    folder = Path(args.output)
    folder.mkdir(exist_ok=False, parents=True)
    manifest = dict(
        **provenance(cfg),
        torch=str(torch.__version__),
        args=vars(args),
        start=start,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    )
    (folder / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf8"
    )
    with (folder / "train.jsonl").open("x", encoding="utf8") as log:
        for i in range(start, start + args.updates):
            # Update-indexed streams make restart independent of prior process RNG state.
            seed = int(np.random.SeedSequence([args.seed, i]).generate_state(1)[0])
            torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            begin = perf_counter()
            batch, reward = rollout(model, cfg, device, seed, args.steps)
            metrics = update(model, optim, batch)
            wall = perf_counter() - begin
            metrics.update(
                wall_s=wall,
                steps_per_s=args.steps / wall,
                peak_torch_bytes=torch.cuda.max_memory_allocated(device)
                if device.type == "cuda"
                else None,
            )
            line = json.dumps(
                dict(update=i + 1, rollout_seed=seed, reward=reward, **metrics),
                allow_nan=False,
            )
            print(line, flush=True)
            print(line, file=log, flush=True)
            tmp = folder / "checkpoint.tmp"
            torch.save(
                dict(
                    model=model.state_dict(),
                    optim=optim.state_dict(),
                    completed=i + 1,
                    spec=spec,
                ),
                tmp,
            )
            tmp.replace(folder / "checkpoint.pt")
    print(folder.resolve())
