"""Single-aircraft CPU ONNX Runtime pilot. The simulation CLI needs no PyTorch."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .control import command, rules
from .height import History, Correction
from .env import Fleet
from .inputs import H, features
from .scene import Case, NAMES
from .schedules import TUNED, PROGRESS, DELAYED, read_development_winners
from .reflection import ReflectionFleet
from .options import PAIRS, OptionState, delivered, load_slow

from .service import set_service

SLOW = ("full", "partial", "quality", *PAIRS)
TARGETS = ("M", "S", "J", "override")

DEPLOY = Path(__file__).resolve().parents[2] / "results43" / "onnx"


@dataclass
class Action:
    slots: np.ndarray
    cmd: np.ndarray
    logits: np.ndarray


class RuntimePilot:
    """Stream observation -> optional event -> recurrent actor -> shared flight limits."""

    spatial = True

    def __init__(self, directory=DEPLOY, kind="motion", booking=None):
        import onnxruntime as ort

        if kind not in (
            "joint",
            "motion",
            "state",
            "tuned",
            "distance",
            "height",
            *TARGETS,
        ):
            raise ValueError(kind)
        if booking and (
            kind != "height"
            or booking
            not in ("tuned", "delayed", "coverage", "retuned", "prior_best", *SLOW)
        ):
            raise ValueError("use the height model with an eight-shot booking rule")
        self.kind = kind
        if kind in ("M", "override"):
            booking = "DT"
        self.actor_name = {
            "joint": "joint",
            "override": "J",
            "M": "M",
            "S": "S",
            "J": "J",
        }.get(kind, "motion")
        self.slow = (
            load_slow(Path(directory).parent, booking) if booking in SLOW else None
        )
        self.booking = booking
        self.rule = PROGRESS if kind == "distance" else TUNED
        if booking == "delayed":
            self.rule = DELAYED
        elif booking in ("coverage", "retuned", "prior_best"):
            self.rule = read_development_winners(
                Path(directory).parent / "coverage_fine.csv"
            )[booking]
        self.correction = (
            Correction(Path(directory).parent / "height.npz")
            if kind == "height" or kind in TARGETS
            else None
        )
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1

        def session(name):
            return ort.InferenceSession(
                str(Path(directory) / self.actor_name / (name + ".onnx")),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )

        self.encoder = session("encoder")
        self.actor = session("actor")
        self.value = session("value") if kind == "state" else None
        self.reset()

    def reset(self):
        self.hidden = np.zeros((1, H), np.float32)
        self.history = History(1) if self.correction else None
        self.options = OptionState(1) if self.slow is not None else None

    def decide(self, o, image=None):
        if len(o.active) != 1 or not o.active[0]:
            raise ValueError("provide one live aircraft at a time")
        if self.correction:
            o = self.correction.apply(o, self.history)
        visual = np.zeros((1, 16), np.float32)
        if o.fresh[0]:
            if o.volume is None or len(o.volume) != 1:
                raise ValueError("a fresh frame requires a volume")
            visual = self.encoder.run(None, {"volume": o.volume.astype(np.float32)})[0]
        x = features(o)
        selected = (
            rules(o, "track")
            if self.kind not in ("joint", "S", "J")
            else np.array([-1])
        )
        if self.options is not None:
            args = (
                {"fixed": self.slow}
                if isinstance(self.slow, np.ndarray)
                else {"policy": self.slow}
            )
            selected = self.options.choose(o, image, **args)
        elif self.kind in ("tuned", "distance", "height"):
            selected = self.rule.choose(o)
        if self.value is not None and o.eligible[0]:
            selected = self.value.run(
                None, dict(features=x, baseline=selected.astype(np.int64))
            )[0]
        slots, move, self.hidden, logits = self.actor.run(
            None,
            dict(
                features=x,
                visual=visual,
                memory=self.hidden,
                override=selected.astype(np.int64),
            ),
        )
        return Action(slots.astype(int), command(o, move), logits)


def simulate(case, pilot, engine, *, prior=0.0, wide=False, blocks=False):
    e = (
        ReflectionFleet([case], engine, True, prior)
        if prior
        else Fleet([case], engine, True)
    )
    if wide or blocks:
        # Keep the estimator and clock interventions independent.
        set_service([case], e.service, "wide" if wide else "blocks")
    pilot.reset()
    while not e.status[0]:
        decision = pilot.decide(e.observe(), delivered(e))
        e.step(decision.cmd, decision.slots)
    return e.metrics()[0]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=DEPLOY)
    p.add_argument(
        "--model",
        choices=["motion", "joint", "state", "tuned", "distance", "height"],
        default="motion",
    )
    p.add_argument("--seed", type=int, default=11005)
    p.add_argument("--family", choices=NAMES, default="sway")
    p.add_argument("--delay", type=int, default=300)
    p.add_argument("--budget", type=int, default=12)
    p.add_argument("--jitter", type=int, default=0)
    p.add_argument("--engine", choices=["auto", "python", "native"], default="auto")
    p.add_argument("--reflection-prior", type=float, default=0.0)
    profiles = p.add_mutually_exclusive_group()
    profiles.add_argument(
        "--blocks",
        action="store_true",
        help="one-second blocks, requires --delay 200 --jitter 0",
    )
    profiles.add_argument(
        "--wide",
        action="store_true",
        help="discrete 125-275 ms service, requires --delay 200 --jitter 0",
    )
    a = p.parse_args()
    case = Case(a.seed, a.family, a.delay, a.budget, a.jitter)
    result = simulate(
        case,
        RuntimePilot(a.folder, a.model),
        a.engine,
        prior=a.reflection_prior,
        wide=a.wide,
        blocks=a.blocks,
    )
    print(json.dumps(result, default=lambda v: v.item(), indent=2))
