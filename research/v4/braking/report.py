"""Paired analysis with intact layout blocks and common resampling across arms."""

import argparse
import csv
import numpy as np
from ..approach.spec import save
from ..intervention.paired import interval
from .safety import endpoints, describe
from .spec import ARMS, PAIRS, SEEDS, FACTORIAL, REGIMES, ROOT, file, jobs, layouts


def write(name, rows):
    with (ROOT / name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        w.writeheader()
        w.writerows(rows)


def load(split, source=file):
    parts = []
    for j in jobs(split):
        with np.load(source(j), allow_pickle=False) as a:
            np.testing.assert_array_equal(a["layouts"], layouts(split))
            parts.append({k: v for k, v in a.items() if k != "layouts"})
    dims = (len(SEEDS), len(FACTORIAL), len(REGIMES))
    return {
        # Match the reduction order after saving/reloading an NPZ archive.
        k: np.ascontiguousarray(
            np.stack([v[k] for v in parts])
            .reshape(*dims, *x.shape)
            .swapaxes(1, 3)
            .swapaxes(2, 3)
        )
        for k, x in parts[0].items()
    }


class Paired:
    """Take two-way bootstrap means/ratios; no independent resampling of conditions."""

    def __init__(self, shape, n=10000):
        s, length, _, _ = shape
        rng = np.random.default_rng(431)
        self.seed = rng.multinomial(s, np.full(s, 1 / s), size=n) / s
        self.layout = (
            rng.multinomial(length, np.full(length, 1 / length), size=n) / length
        )
        self.shape = shape

    def samples(self, x):
        if x.shape != self.shape:
            raise ValueError("expected [weight, layout, sensor, regime]")
        return (self.seed * (self.layout @ x.mean(axis=(2, 3)).T)).sum(1)

    def estimate(self, x, mask=None):
        if mask is None:
            obs = x
            draw = self.samples(x)
        else:
            obs = x[mask]
            denom = self.samples(mask)
            supported = denom > 0
            draw = self.samples(np.where(mask, x, 0))[supported] / denom[supported]
        if not np.isfinite(obs).all():
            raise ValueError("nonfinite paired observation")
        if not len(obs):
            return dict(n=0, delta=None, low=None, high=None, draws=0)
        low, high = interval(draw)
        return dict(
            n=len(obs.ravel()), delta=obs.mean(), low=low, high=high, draws=len(draw)
        )


def unpack(data):
    return {
        arm: {k: v[..., i] for k, v in data.items() if v.ndim == 5}
        for i, arm in enumerate(ARMS)
    }


def audit(a):
    choice = a["choice"]
    if not (np.isin(choice, range(6)) & ((a["tick"] >= 0) | (choice == 0))).all():
        raise ValueError("choice out of bounds")
    models = unpack(a)
    rows = []
    for arm, ref, mask in [
        ("B", "O", choice < 3),
        ("H", "O", choice < 3),
        ("V", "O", choice % 3 == 0),
        ("U", "V", choice < 3),
        ("C", "U", ~a["capped"]),
        ("C", "B", choice % 3 == 0),
    ]:
        x, y = models[arm], models[ref]
        mismatch = np.logical_or.reduce([x[k] != y[k] for k in x if k != "speed"])
        rows.append(
            dict(
                arm=arm,
                ref=ref,
                n=mask.sum(),
                changed=(mask & mismatch).sum(),
                speed_max=np.max(abs(x["speed"] - y["speed"])[mask], initial=0),
            )
        )
    return rows


def analysis(split, data):
    arms = unpack(data)
    v = {k: endpoints(r) for k, r in arms.items()}
    b = Paired(data["tick"].shape)
    selected = data["choice"] >= 3
    summaries = [dict(split=split, arm=name, **describe(a)) for name, a in arms.items()]
    changes, transitions = [], []
    for name, ref in PAIRS:
        x, y = v[name], v[ref]
        common = (x["g1_pass"] == 1) & (y["g1_pass"] == 1)
        for key in x:
            delta = x[key] - y[key]
            changes.append(
                dict(
                    split=split,
                    arm=name,
                    ref=ref,
                    metric=key,
                    group="all",
                    **b.estimate(delta),
                )
            )
            if (name, ref) == ("B", "O") and key in (
                "success",
                "g1",
                "g2",
                "collision_v2",
            ):
                changes.append(
                    dict(
                        split=split,
                        arm=name,
                        ref=ref,
                        metric=key,
                        group="selected",
                        **b.estimate(delta, selected),
                    )
                )
        changes.append(
            dict(
                split=split,
                arm=name,
                ref=ref,
                metric="success",
                group="both_pass_g1",
                **b.estimate(x["success"] - y["success"], common),
            )
        )
        for r in ("success", "g1", "g2", "boundary", "timeout"):
            for t in ("success", "g1", "g2", "boundary", "timeout"):
                transitions.append(
                    dict(
                        split=split,
                        arm=name,
                        ref=ref,
                        from_outcome=r,
                        to_outcome=t,
                        count=int((y[r] * x[t]).sum()),
                    )
                )
    return summaries, changes, transitions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--archive", action="store_true", help="Recompute from the consolidated archive"
    )
    args = parser.parse_args()
    result = {
        k: [] for k in ("safety", "paired", "transitions", "invariance", "coverage")
    }
    for split in ("smoke",) if args.smoke else ("main", "shift"):
        dst = ROOT / f"flights_{split}.npz"
        if args.archive:
            with np.load(dst, allow_pickle=False) as z:
                np.testing.assert_array_equal(layouts(split), z["layouts"])
                data = {k: v for k, v in z.items() if k != "layouts"}
        else:
            data = load(split)
        checks = audit(data)
        print(
            split, "unchanged mismatches", sum(r["changed"] for r in checks), flush=True
        )
        result["invariance"].extend(dict(split=split, **r) for r in checks)
        c = data["choice"]
        result["coverage"].append(
            dict(
                split=split,
                missions=c.size,
                triggered=(data["tick"] >= 0).sum(),
                brake=(c >= 3).sum(),
                adjust=(c % 3 != 0).sum(),
                both=(c >= 4).sum(),
                capped=data["capped"].sum(),
            )
        )
        if not args.smoke and not args.archive:
            save(dst, layouts=layouts(split), **data)
        for key, rows in zip(
            ("safety", "paired", "transitions"), analysis(split, data)
        ):
            result[key].extend(rows)
    if not args.smoke:
        for key, rows in result.items():
            write(key + ".csv", rows)


if __name__ == "__main__":
    main()
