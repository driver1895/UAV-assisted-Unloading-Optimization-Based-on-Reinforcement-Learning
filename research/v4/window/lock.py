"""Check the frozen study's exact artifacts before running or scoring new worlds."""

import hashlib
import json
from .spec import ROOT, MODELS


def freeze(root=ROOT):
    paths = [root / (m + ".npz") for m in MODELS]
    paths += [root.parent / "results44" / "belief.npz"]
    return {
        p.relative_to(root.parent).as_posix(): hashlib.sha256(
            p.read_bytes()
        ).hexdigest()
        for p in paths
    }


def verify(root=ROOT):
    locked = json.loads((root / "locked.json").read_text(encoding="utf8"))
    if locked["files"] != freeze(root):
        raise ValueError("model or calibration changed since freezing")
    return locked["params"]
