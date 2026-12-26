"""Command-line entry points for AeroNav."""

import argparse
from datetime import datetime
from .config import Config
from .env.world import SCENES


def main():
    cli = argparse.ArgumentParser(prog="aeronav")
    sub = cli.add_subparsers(required=True, dest="operation")
    ev = sub.add_parser("eval", help="Run the B0 controller")
    ev.add_argument("--scenes", nargs="+", choices=SCENES, default=list(SCENES))
    ev.add_argument(
        "--modes", nargs="+", choices=["normal", "burst", "shuffle"], default=["normal"]
    )
    ev.add_argument("--seeds", nargs="+", type=int, default=[0])
    train = sub.add_parser("ppo", help="Smoke-test PPO, optional torch dependency")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--steps", type=int, default=64)
    train.add_argument("--updates", type=int, default=1)
    train.add_argument("--resume")
    train.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    for parser in (ev, train):
        parser.add_argument("--config")
        parser.add_argument("--output")
    replay = sub.add_parser("report", help="Build an offline HTML replay")
    replay.add_argument("folder")
    args = cli.parse_args()
    if args.operation == "report":
        from .report import report

        report(args.folder)
        return
    cfg = Config.load(args.config)
    args.output = args.output or datetime.now().strftime(
        f"runs/{args.operation}-%Y%m%d-%H%M%S-%f"
    )
    if args.operation == "eval":
        from .evaluate import evaluate

        if min(args.seeds) < 0 or any(
            len(set(a)) != len(a) for a in (args.seeds, args.scenes, args.modes)
        ):
            cli.error("Provide unique scenes, modes and non-negative seeds")
        evaluate(cfg, args.scenes, args.modes, args.seeds, args.output)
    else:
        from .ppo import train_ppo

        train_ppo(cfg, args)


if __name__ == "__main__":
    main()
