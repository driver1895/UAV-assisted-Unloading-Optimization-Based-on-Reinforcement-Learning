"""Locked eight- and six-frame study. The only search over completed trials is descriptive."""

import numpy as np
from ..window.score import write
from ..approach.spec import save
from .world import design, SEEDS, ROOT, sha
from .data import read, file, POLICY
from .execute import act
from .policy import ARMS, rule
from .physics import A, SLOT, SPEED, AXES
from .metrics import aggregate, NAMES, interval
from . import late

PAIRS = (
    ("cf", "geometry"),
    ("cf", "parent"),
    ("cf", "ppo"),
    ("cf", "late"),
    ("geometry", "late"),
    ("geometry", "parent"),
    ("ppo", "geometry"),
    ("ppo", "parent"),
    ("late", "parent"),
    ("cf", "sense"),
    ("cf", "motion"),
    ("sense", "geometry"),
    ("motion", "geometry"),
    ("cf", "no_gain"),
    ("cf", "no_revision"),
    ("cf", "no_speed"),
)


def ceiling(a, choice, cfg):
    win = a["status"] == 1
    r = np.arange(len(win))
    i = choice[:, 0]
    g = cfg[-1]
    v = cfg[1]
    # If the second request is unreachable, its columns are exact repeats.
    j = rule(a["x2"].reshape(-1, a["x2"].shape[-1]), 1, cfg).reshape(len(r), A)
    follow = win[r[:, None], np.arange(A), j]
    anchored = follow[r, i, g]
    tied = win[:, :, :, g].any(2)
    sense = tied[:, v::3].any(1)
    motion = (follow.any(2) & (SLOT[None, :] == SLOT[i, None])).any(1)
    all_ok = win.any((1, 2, 3))
    index = dict(
        geometry=anchored,
        only_last_slot=win[r, i, :, g].any(1),
        late_feedback=win[r, i].any((1, 2)),
        two_slots=sense,
        only_speed=(follow[:, :, g] & (SLOT[None, :] == SLOT[i, None])).any(1),
        only_gains=follow[r, i].any(1),
        motion=motion,
        slots_speed=tied.any(1),
        all=all_ok,
        requires_both=all_ok & ~(motion | sense),
        always=win.all((1, 2, 3)),
    )
    if not np.all(anchored <= sense) or not np.all(anchored <= motion):
        raise ValueError("missing geometry from search")
    return index


def score(split, cfg, draws=10000):
    b, a = read(split)
    s = design(split)
    k = a["row"]
    cases = {"parent": [b]}
    if split in ("test", "six"):
        cases["late"] = [late.read(split)]
    paths = {}
    diag = []
    for arm in ARMS[2:]:
        outcomes = []
        actions = []
        for seed in (0,) if arm == "geometry" else SEEDS:
            v, choice, t = act(b, a, arm, seed, cfg)
            outcomes.append(v)
            actions.append(choice)
            r = choice[:, 1] >= 0
            g = choice[:, 2] >= 0
            diag.append(
                dict(
                    arm=arm,
                    seed=seed,
                    events=len(k),
                    revised=r.sum(),
                    updated=g.sum(),
                    early_ms=(
                        1000 * np.array([0.0, 0.4, 0.9])[choice[:, 0] // 3]
                    ).mean(),
                    speed_target=SPEED[choice[:, 0]].mean(),
                    y_gain=AXES[choice[g, 2], 0].mean(),
                    z_gain=AXES[choice[g, 2], 1].mean(),
                    conditional=(v["status"][k] == 1).mean(),
                )
            )
        cases[arm] = outcomes
        paths[arm] = np.stack(actions)
    opportunity = ceiling(a, paths["geometry"][0], cfg)
    np.testing.assert_array_equal(
        opportunity["geometry"], cases["geometry"][0]["status"][k] == 1
    )
    ceilings = []
    panels = []
    for panel in ("all", *np.unique(s["panels"])):
        group = (
            s["panels"] == panel if panel != "all" else np.ones(len(s["keys"]), bool)
        )
        use = group[k]
        ceilings.append(
            dict(
                panel=panel,
                n=group.sum(),
                events=use.sum(),
                parent=(b["status"][k[use]] == 1).sum(),
                **{q: z[use].sum() for q, z in opportunity.items()},
            )
        )
        for arm, groupdata in cases.items():
            panels.append(
                dict(
                    panel=panel,
                    arm=arm,
                    n=group.sum(),
                    success=np.mean([v["status"][group] == 1 for v in groupdata]),
                    eligible_success=np.mean(
                        [v["status"][k[use]] == 1 for v in groupdata]
                    ),
                )
            )
    print(split, "scoring", len(k), flush=True)
    values, by_seed = aggregate(cases, draws)
    points = [
        dict(arm=arm, **dict(zip(NAMES, m[0], strict=True)))
        for arm, m in values.items()
    ]
    pairs = []
    for arm, ref in PAIRS:
        if ref not in cases or arm not in cases:
            continue
        x, y = [
            np.stack([v["status"] == 1 for v in cases[name]]) for name in (arm, ref)
        ]
        wins, losses = (x & ~y).sum(1).mean(), (y & ~x).sum(1).mean()
        delta = values[arm] - values[ref]
        np.testing.assert_allclose(
            delta[0, 0] * len(b["status"]), wins - losses, rtol=0, atol=1e-9
        )
        pairs.append(
            dict(arm=arm, ref=ref, gains=wins, losses=losses, **interval(delta))
        )
    interaction = values["cf"] - values["motion"] - values["sense"] + values["geometry"]
    pairs.append(dict(arm="interaction", ref="factorial", **interval(interaction)))
    for name, rows in (
        ("summary", points),
        ("pairs", pairs),
        ("seeds", by_seed),
        ("panels", panels),
        ("opportunity", ceilings),
        ("actions", diag),
    ):
        write(split + "_" + name + ".csv", rows, ROOT)
    if split in ("test", "six"):
        save(
            ROOT / (split + "_choices.npz"),
            **paths,
            source=sha(file(split)),
            lock=sha(POLICY),
            row=k,
        )
    print(split, "done", flush=True)


if __name__ == "__main__":
    from .freeze import freeze

    cfg = freeze()
    for split in ("test", "six"):
        score(split, cfg)
