"""Audit saved 4.9K/L flights with NumPy. No training or bootstrap resampling."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / "research"
FIELDS = ("status", "passed", "speed", "ticks", "shots", "work", "delivered")
HZ = 200  # Physics ticks per simulated second.


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    data = path.read_bytes()
    if path.suffix in (".csv", ".json"):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def check_values(record, **expected):
    for key, value in expected.items():
        if not np.isclose(float(record[key]), value, rtol=0, atol=1e-10):
            raise ValueError(f"{key}: recorded {record[key]}, computed {value}")


def verify_branches(data, arms):
    """Recover every flight from the selected branch or its untriggered parent."""
    indices = data["root_row"]
    count, actions = data["root_status"].shape
    grid = np.broadcast_to(np.arange(actions), (count, actions))
    np.testing.assert_array_equal(data["root_choice"][:, :, 0], grid)
    times = np.broadcast_to(data["root_t1"][:, None], grid.shape)
    np.testing.assert_array_equal(data["root_times"][:, :, 0], times)
    if not np.isin(data["root_status"], [1, 2, 3, 4]).all():
        raise ValueError("Incomplete branch outcomes")
    for arm in arms:
        first = data[f"{arm}_choice"][:, 0]
        np.testing.assert_array_equal(np.flatnonzero(first >= 0), indices)
        selected = first[indices]
        for key in (*FIELDS, "choice", "times"):
            actual = data[f"{arm}_{key}"]
            if key in FIELDS:
                expected = data[f"base_{key}"].copy()
            else:
                expected = np.full_like(actual, -1)
            expected[indices] = data[f"root_{key}"][np.arange(count), selected]
            np.testing.assert_array_equal(actual, expected, err_msg=f"{arm}/{key}")


def metrics(data, arm):
    status = data[f"{arm}_status"]
    speed = data[f"{arm}_speed"]
    passed = data[f"{arm}_passed"]
    hit = status == 2
    # Success has zero cost, timeout costs one, other failures scale with speed.
    cost = np.where(status == 1, 0.0, np.where(status == 4, 1.0, (speed / 3) ** 2))
    worst_fifth = np.sort(cost)[-len(cost) // 5 :].mean()
    return dict(
        success=(status == 1).mean(),
        collision=hit.mean(),
        collision_v2=(hit * speed**2).mean(),
        first_gate=(hit & (passed == 0)).mean(),
        second_gate=(hit & (passed == 1)).mean(),
        boundary=(status == 3).mean(),
        timeout=(status == 4).mean(),
        shots=data[f"{arm}_shots"].mean(),
        busy_s=data[f"{arm}_work"].mean() / HZ,
        duration_s=data[f"{arm}_ticks"].mean() / HZ,
        severity=cost.mean(),
        cvar=worst_fifth,
        risk=0.75 * cost.mean() + 0.25 * worst_fifth,
    )


def paired(wins, arm, reference):
    candidate, baseline = wins[arm], wins[reference]
    return np.count_nonzero(candidate & ~baseline), np.count_nonzero(baseline & ~candidate)


def check(folder):
    audit = json.loads((folder / "confirm_audit.json").read_text(encoding="utf-8"))
    for name, expected in {**audit["artifacts"], "lock.json": audit["tag"]}.items():
        if digest(folder / name) != expected:
            raise ValueError(f"SHA-256 mismatch for {folder / name}")
    summary = rows(folder / "confirm_summary.csv")
    arms = [row["arm"] for row in summary]
    with np.load(folder / "confirm_raw.npz", allow_pickle=False) as archive:
        data = dict(archive)
    policies = {key.rsplit("_", 1)[0] for key in data if key.endswith("_choice")} - {"root"}
    if set(arms) != policies or len(arms) != len(policies):
        raise ValueError("Summary and flight archive disagree on policies")
    if data["tag"].item() != audit["tag"]:
        raise ValueError("Flight archive belongs to another experiment")
    np.testing.assert_array_equal(data["keys"], np.arange(audit["first"], audit["last"] + 1))
    n = len(data["keys"])
    triggers = len(data["root_row"])
    flights = n * len(arms)
    check_values(
        audit,
        layouts=n,
        triggers=triggers,
        direct_flights=flights,
        root_outcomes=data["root_status"].size,
        mismatches=0,
        max_speed_error=0,
    )
    verify_branches(data, arms)

    wins = {arm: data[f"{arm}_status"] == 1 for arm in arms}
    points = {arm: metrics(data, arm) for arm in arms}
    for row in rows(folder / "confirm_pairs.csv"):
        arm, ref = row["arm"], row["ref"]
        saved, lost = paired(wins, arm, ref)
        if "wins" in row:
            check_values(row, wins=saved, losses=lost)
        else:
            check_values(row, rescued=saved, lost=lost)
        check_values(row, **{k: v - points[ref][k] for k, v in points[arm].items()})

    print(f"\n{folder.name} | {n:,} layouts | {triggers:,} triggers | {flights:,} flights")
    print("policy         passed  success  rescued  lost    net  (vs geometry)")
    for row in summary:
        arm = row["arm"]
        changed = np.count_nonzero(data[f"{arm}_choice"][:, 0] != data["geometry_choice"][:, 0])
        saved, lost = paired(wins, arm, "geometry")
        check_values(row, changed=changed, **points[arm])
        if "layouts" in row:
            check_values(
                row, layouts=n, triggers=triggers, rescued=saved, lost=lost, net=saved - lost
            )
        else:
            check_values(row, n=n, triggered=triggers)
        print(
            f"{arm:14} {wins[arm].sum():6} {wins[arm].mean():8.3%} {saved:8} {lost:5} {saved - lost:+6}"
        )


if __name__ == "__main__":
    for stage in ("results49k", "results49l"):
        check(ROOT / stage)
    print("\nOK: hashes, selected branches, flight metrics and paired counts agree.")
