"""Layout separation, model identity and immutable run parameters."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "results49c"
LAB = ROOT.parents[1]
RUN = LAB / "runs" / "conditional"
SOURCE = ROOT.parent / "results43"
PANELS = ("id", "accel", "stops", "turn", "impulse", "shift")
SOURCES = PANELS[:3]
SEEDS = tuple(range(5))
ARMS = ("P", "R")
STD = (0.18, 0.18, 0.18)
ALPHA = 0.20
WEIGHT = 0.25
TOL = 0.01
LIMIT = 0.0025
SCHEMA = "conditional-v1"


@dataclass(frozen=True)
class Experiment:
    name: str
    first: int
    batch: int
    checkpoints: tuple
    dev: tuple
    test: tuple

    @property
    def updates(self):
        return self.checkpoints[-1]

    def ids(self, split):
        start, n = getattr(self, split)
        return np.arange(start, start + n, dtype=np.int64)


PROFILES = {
    "smoke": Experiment("smoke", 300001, 24, (1, 2, 3), (300101, 12), (300121, 16)),
    "cpu": Experiment("cpu", 310001, 96, (32, 64, 96), (320001, 192), (360001, 512)),
    "card_smoke": Experiment(
        "card_smoke", 590001, 96, (1, 2, 4), (590501, 24), (590601, 24)
    ),
    "card": Experiment(
        "card", 600001, 384, (128, 256, 384, 512), (800001, 512), (900001, 1024)
    ),
}


def initial(seed):
    if seed not in SEEDS:
        raise ValueError("unrecognized base weight")
    return SOURCE / "target_models" / f"s{seed}" / "M_16.pt"


def sha(path):
    path = Path(path)
    data = path.read_bytes()
    # The first CPU locks were created from Windows CSV/JSON files. A Git
    # checkout or archive may convert CRLF to LF. Canonicalize only these
    # study records to the original bytes. All binary assets stay byte-exact.
    if path.suffix in (".csv", ".json") and path.resolve().is_relative_to(ROOT):
        data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    return hashlib.sha256(data).hexdigest()


def store(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.json")
    temp.write_text(
        json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf8",
    )
    temp.replace(path)


def folder(profile):
    return ROOT if profile.name == "cpu" else RUN / profile.name


def checkpoint(profile, seed, arm, update, root=None):
    if arm not in ARMS or seed not in SEEDS or update not in profile.checkpoints:
        raise ValueError("unexpected checkpoint")
    return (root or folder(profile)) / "models" / f"s{seed}" / f"{arm}_{update}.pt"


def weights(path, model, arm, seed, step, profile):
    from ..dynamic.train import atomic

    path.parent.mkdir(exist_ok=True, parents=True)
    atomic(
        dict(
            schema=SCHEMA,
            arm=arm,
            seed=seed,
            update=step,
            profile=profile.name,
            model={k: p.detach().cpu() for k, p in model.state_dict().items()},
        ),
        path,
    )
