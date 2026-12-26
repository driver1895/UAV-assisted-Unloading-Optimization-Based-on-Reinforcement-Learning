"""Rebuild the standalone 4.9L viewer using actual trajectories and frozen decisions."""

import argparse
import csv
import json

import numpy as np
import torch

from ..dynamic.scene import HZ, CFG
from ..lookback.demo import record
from ..timing.control import PRE
from ..twostep.physics import SLOT, SPEED
from ..twostep.world import WAIT, part, sha
from .compare import PRIMARY, quota
from .confirm import audit, design, unpack
from .freeze import ROOT, read, verify
from .policy import probabilities, models


def table(name):
    with (ROOT / f"confirm_{name}.csv").open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def verified_data():
    lock = verify(ROOT)
    marker = read(ROOT / "confirm_audit.json")
    if marker["tag"] != sha(ROOT / "lock.json") or any(
        sha(ROOT / k) != value for k, value in marker["artifacts"].items()
    ):
        raise ValueError("independent evidence changed")
    s = design()
    base, roots, groups = unpack(ROOT / "confirm_raw.npz", marker["tag"], s)
    fitted = read(ROOT / "models.json")
    _, choices = audit(base, roots, groups, lock, fitted)
    p = probabilities(models(), roots["x1"], roots["history"])
    np.testing.assert_array_equal(p, roots["p"])
    return lock, marker, s, roots, groups, choices


def scenarios(lock, s, roots, groups, choices):
    # Fixed common-state comparisons use both nominations even when an
    # online policy would abstain. Other cases use the logged online actions.
    idx = roots["row"]
    r = np.arange(len(idx))
    win = roots["status"] == 1
    geometry = groups["geometry"]["choice"][idx, 0]
    raw = choices["history"].action
    joint = choices["joint"].action
    ok, a, b = (win[r, i] for i in (geometry, raw, joint))
    common = quota(choices["history"].score, PRIMARY)
    changed = groups["history"]["choice"][idx, 0] != geometry
    abstained = groups["cal_history"]["choice"][idx, 0] == geometry
    online = groups["joint"]["choice"][idx, 0]
    cases = (
        ("prevent", common & ok & ~a & b, raw, joint, "matched"),
        ("recover", common & ~ok & ~a & b, raw, joint, "matched"),
        ("reverse", common & ok & a & ~b, raw, joint, "matched"),
        ("decline", changed & abstained & ok & ~a, raw, geometry, "calibration"),
        ("forgone", changed & abstained & ~ok & a, raw, geometry, "calibration"),
        ("live_win", ~ok & win[r, online], geometry, online, "live"),
        ("live_loss", ok & ~win[r, online], geometry, online, "live"),
    )
    results, used = [], set()
    for label, match, left, right, mode in cases:
        found = [i for i in np.flatnonzero(match) if i not in used]
        if not found:
            continue
        # Prefer a nontrivial approach for the playback. Otherwise use the
        # first qualifying layout. Never change the population estimates.
        i = next(
            (j for j in found if roots["x1"][j, PRE.index("dist")] >= 2.5), found[0]
        )
        used.add(i)
        details, paths, outcomes, pilot = record(part(s, [idx[i]]), lock["cfg"])
        for key, y in outcomes.items():
            if key in roots:
                np.testing.assert_allclose(
                    y, roots[key][i], rtol=0, atol=1e-9 if key == "speed" else 0
                )
        np.testing.assert_array_equal(pilot.choice, roots["choice"][i])
        np.testing.assert_array_equal(pilot.times, roots["times"][i])
        np.testing.assert_allclose(
            details["receipts"], roots["history"][i], atol=5.1e-6, rtol=0
        )
        selected = [int(left[i]), int(right[i])]
        results.append(
            dict(
                label=label,
                mode=mode,
                count=int(match.sum()),
                key=details["key"],
                family=details["family"],
                aperture=details["aperture"],
                distance=details["distance"],
                paths=[paths[j] for j in selected],
                actions=selected,
                geometry=int(geometry[i]),
                proposals={
                    name: dict(
                        action=int(item.action[i]),
                        p=item.p[i].astype(float).tolist(),
                        score=float(item.score[i]),
                    )
                    for name, item in choices.items()
                    if name in ("history", "cal_history", "joint")
                },
                actual={
                    name: int(group["choice"][idx[i], 0])
                    for name, group in groups.items()
                },
            )
        )
    if not results:
        raise ValueError("no demonstrable pairs")
    return results


def main(check=False):
    torch.set_num_threads(1)
    lock, audit_info, s, roots, groups, choices = verified_data()
    data = dict(
        summary=table("summary"),
        budgets=table("budgets"),
        calibration=table("calibration"),
        calibrated=table("calibrated_ci"),
        matched=table("matched_ci"),
        pairs=table("pairs"),
        keys=[audit_info["first"], audit_info["last"]],
        checks=audit_info["direct_flights"],
        tag=audit_info["tag"],
        threshold=lock["selection"]["threshold"],
        rate=PRIMARY,
        waits=np.rint(1000 * WAIT[SLOT]).astype(int).tolist(),
        speed=SPEED.tolist(),
        radius=CFG.radius,
        hz=HZ,
        cases=scenarios(lock, s, roots, groups, choices),
    )
    path = ROOT / "index.html"
    prior = path.read_text(encoding="utf8")
    marker = '<script type="application/json" id="evidence">'
    before, rest = prior.split(marker)
    after = rest.split("</script>", 1)[1]
    payload = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    page = before + marker + payload.replace("<", r"\u003c") + "</script>" + after
    if check:
        if page != prior:
            raise ValueError("viewer no longer reproduces the recorded flights")
    else:
        path.write_text(page, encoding="utf8", newline="\n")
    print("verified pairs", [(r["label"], r["key"]) for r in data["cases"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    main(parser.parse_args().check)
