"""Sample a decision on a clean B0 flight and fork four closed-loop rollouts."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aeronav.branches import probe
from aeronav.config import Config
from aeronav.env.sim import Sim
from aeronav.env.world import SCENES
from aeronav.evaluate import provenance
from aeronav.policies.geometric import Geometric


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--scene", choices=SCENES, default="shelves")
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--decision", type=int, default=40)
    cli.add_argument("--missed", type=int, default=8)
    cli.add_argument("--horizon", type=float, default=1.5)
    cli.add_argument("--config")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    cfg = Config.load(args.config)
    s = Sim(cfg)
    policy = Geometric(cfg)
    s.reset(args.scene, args.seed)
    if args.decision < 1 or args.missed < 0:
        cli.error("Expected positive decision and nonnegative missed slots")
    for _ in range(args.decision):
        s.step(policy.act(s.obs))
        if s.outcome:
            cli.error("Snapshot is past the end of the episode")
    if s.tick + round(cfg.physics_hz * args.horizon) > s.deadline:
        cli.error("Insufficient time before deadline")
    outputs = probe(s, policy, args.missed, args.horizon)
    if args.missed == 0:
        if outputs["N1"] != outputs["B1"] or outputs["N2"] != outputs["B2"]:
            raise RuntimeError("Unperturbed branches diverged")

    def collision(key):
        return int(outputs[key]["outcome"] in ("collision", "boundary"))

    stats = {key: result["outcome"] for key, result in outputs.items()}
    stats.update(
        delta_full=collision("B1") - collision("N1"),
        delta_slow=collision("B2") - collision("N2"),
    )
    record = dict(
        **provenance(cfg),
        scene=args.scene,
        seed=args.seed,
        decision=args.decision,
        missed=args.missed,
        horizon_s=args.horizon,
        start_pos=s.pos.tolist(),
        start_vel=s.vel.tolist(),
        branches=outputs,
        summary=stats,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as file:
        json.dump(record, file, indent=2, allow_nan=False)
    print(stats, args.output.resolve())


if __name__ == "__main__":
    main()
