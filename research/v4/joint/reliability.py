"""Prequential reliability, matched negative controls and whole-session bootstrap."""

import argparse
import numpy as np
import torch
from ..approach.spec import save
from ..window.score import write
from .cohort import read, jobs, join, verify_lock
from .spec import ROOT, RUN, PANELS, TRAIN
from .online import forward, METHODS
from .risk import forecasts, model

PAIRS = (
    ("static", "F"),
    ("static", "geom"),
    ("filter", "static"),
    ("filter", "rate"),
    ("filter", "ridge64"),
    ("filter", "ridge512"),
    ("ridge64", "static"),
    ("ridge512", "static"),
)
BINS = 10


def histogram(p, y):
    ids = np.minimum((p * BINS).astype(int), BINS - 1)
    n = np.bincount(ids, minlength=BINS)
    return (
        n,
        np.bincount(ids, weights=p, minlength=BINS),
        np.bincount(ids, weights=y, minlength=BINS),
    )


def score(p, y):
    if (
        p.shape != y.shape
        or not len(y)
        or not np.isin(y, (0, 1)).all()
        or not (np.isfinite(p) & (p >= 0) & (p <= 1)).all()
    ):
        raise ValueError("unresolved or missing probability")
    n, x, t = histogram(p, y)
    q = p.clip(1e-7, 1 - 1e-7)
    return dict(
        n=len(y),
        pred=p.mean(),
        observed=y.mean(),
        bias=(p - y).mean(),
        brier=((p - y) ** 2).mean(),
        nll=-np.where(y == 1, np.log(q), np.log1p(-q)).mean(),
        ece=abs(x - t).sum() / n.sum(),
    )


def audit_inputs(a):
    scored = a["actual"] >= 0
    fired = a["feedback"] >= 0
    if not np.array_equal(fired, a["decision"] >= 0) or (scored & ~fired).any():
        raise ValueError("bad event matching")
    return dict(
        flights=len(fired),
        fired=fired.sum(),
        matched=scored.sum(),
        wrong=a["wrong"].sum(),
        feedback_errors=((a["actual"] != a["feedback"]) & scored).sum(),
        missed_hits=(
            (a["status"][:, None] == 2)
            & (a["passed"][:, None] == np.arange(2))
            & ~scored
        ).sum(),
        hits=(a["status"] == 2).sum(),
        confirmed=(a["actual"] == 1).sum(),
    )


def sessions(split):
    if split not in ("stream", "cal"):
        raise ValueError(split)
    if split == "stream":
        verify_lock()
    size = 7 if split == "stream" else 4
    groups = list(jobs(split))
    values = []
    for s in range(len(groups) // size):
        a = join(read(g) for g in groups[s * size : (s + 1) * size])
        f = forecasts(a, True)
        values.append(
            {
                **{
                    k: a[k]
                    for k in (
                        "keys",
                        "feedback",
                        "actual",
                        "panels",
                        "seed",
                        "decision",
                        "wrong",
                        "status",
                        "passed",
                    )
                },
                **f,
            }
        )
    return {k: np.stack([a[k] for a in values]) for k in values[0]}


def replay(a, shuffle, rates):
    sessions, n = a["keys"].shape
    order = np.stack(
        [
            np.random.default_rng([49048, i]).permutation(n)
            if shuffle
            else np.arange(n)
            for i in range(sessions)
        ]
    )
    values = {k: v[np.arange(sessions)[:, None], order] for k, v in a.items()}
    online = [
        forward(values["static"][s], values["feedback"][s], rates)
        for s in range(sessions)
    ]
    p = {k: values[k] for k in ("F", "geom", "raw", "static")}
    p.update({k: np.stack([z[k] for z in online]) for k in METHODS})
    return values, p


def paired(mask, y, p, weights):
    count = mask.sum((1, 2))
    denominator = weights @ count
    if (denominator <= 0).any():
        raise ValueError("insufficient sessions")
    rows = []
    for left, right in PAIRS:
        z = (((p[left] - y) ** 2 - (p[right] - y) ** 2) * mask).sum((1, 2))
        lo, hi = np.quantile((weights @ z) / denominator, (0.025, 0.975))
        rows.append(
            dict(
                method=left,
                ref=right,
                brier_diff=z.sum() / count.sum(),
                low=lo,
                high=hi,
                draws=len(weights),
            )
        )
    return rows


def tables(a, rates):
    n, length = a["keys"].shape
    rng = np.random.default_rng(49049)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=10000)
    rows = []
    pairs = []
    bins = []
    coverage = []
    for mode in ("ordered", "shuffled"):
        v, p = replay(a, mode == "shuffled", rates)
        y = v["actual"]
        methods = tuple(p)
        active = y >= 0
        groups = {"all": active}
        if mode == "ordered":
            offset = np.arange(length)[None, :, None]
            groups.update(
                start=active & (offset < 16),
                first32=active & (offset % 256 < 32),
                switch32=active & (offset >= 256) & (offset % 256 < 32),
                late128=active & (offset % 256 >= 128),
            )
        for phase, mask in groups.items():
            pairs.extend(
                dict(order=mode, phase=phase, **t) for t in paired(mask, y, p, weights)
            )
            for panel in ("all", *np.unique(v["panels"])):
                selection = (
                    mask
                    if panel == "all"
                    else mask & (v["panels"][:, :, None] == panel)
                )
                if mode == "ordered" and phase == "all":
                    k = (
                        np.ones_like(v["keys"], bool)
                        if panel == "all"
                        else v["panels"] == panel
                    )
                    coverage.append(
                        dict(
                            panel=panel, **audit_inputs({z: t[k] for z, t in v.items()})
                        )
                    )
                for gate in (-1, 0, 1):
                    valid = (
                        selection if gate == -1 else selection & (np.arange(2) == gate)
                    )
                    if not valid.any():
                        continue
                    for m in methods:
                        prob = p[m][valid]
                        observed = y[valid]
                        rows.append(
                            dict(
                                order=mode,
                                phase=phase,
                                panel=panel,
                                gate=gate + 1,
                                method=m,
                                **score(prob, observed),
                            )
                        )
                        if (
                            mode == "ordered"
                            and phase == "all"
                            and gate == -1
                            and panel == "all"
                        ):
                            nn, pp, tt = histogram(prob, observed)
                            bins.extend(
                                dict(
                                    method=m,
                                    bin=i,
                                    n=nn[i],
                                    mean=pp[i] / nn[i] if nn[i] else "",
                                    rate=tt[i] / nn[i] if nn[i] else "",
                                )
                                for i in range(BINS)
                            )
    return rows, pairs, bins, coverage


def main():
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("cal", "stream"))
    p.add_argument("--from-archive", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    split = args.split
    archive = (ROOT if split == "stream" else RUN) / f"{split}.npz"
    if args.from_archive:
        with np.load(archive, allow_pickle=False) as data:
            a = dict(data)
    else:
        a = sessions(split)
        save(archive, **a)
    if (
        set(np.unique(a["panels"])) != set(PANELS if split == "stream" else TRAIN)
        or len(np.unique(a["keys"])) != a["keys"].size
    ):
        raise ValueError("invalid sessions")
    tables_out = tables(a, model()[0]["rate"].numpy())
    for label, table in zip(("scores", "pairs", "bins", "coverage"), tables_out):
        write(split + "_" + label + ".csv", table, ROOT)
    print(tables_out[-1][0])
    for r in tables_out[1]:
        if r["phase"] == "all":
            print(
                r["order"],
                r["method"],
                r["ref"],
                *[round(r[k], 6) for k in ("brier_diff", "low", "high")],
            )


if __name__ == "__main__":
    main()
