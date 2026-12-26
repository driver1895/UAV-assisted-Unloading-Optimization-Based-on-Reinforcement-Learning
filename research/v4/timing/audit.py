"""Live policy and independent replay from takeoff, with no access to the training tree."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from ..window.score import write
from ..braking.safety import terminal
from ..replan.control import Revision
from ..decision.options import fixed
from .confirm import LOCK, check, full
from .policy import Policy, METHODS
from .collect import read, scene, file
from .control import event, updated, encode, pack, posterior, servo, PRE, POST
from .spec import LIMITS, PANELS, ROOT, SEEDS, fleet, part, design, sha
from .experiment import PARENT, METRICS


class Pilot:
    """Owns only flight-local memory. Recreate for each independent batch of missions."""

    def __init__(self, n, agent):
        self.ctrl = Revision(n, fixed(*PARENT))
        self.agent = agent
        self.when = np.full(n, -1, int)
        self.received = np.full(n, -1, int)
        self.slot = np.full(n, -1, int)
        self.gain = np.zeros(n)
        self.prior = np.zeros((n, 30))
        self.post = np.zeros_like(self.prior)
        self.post[:, 0] = -1
        self.x1 = np.zeros((n, len(PRE)), "f")
        self.x2 = np.zeros((n, len(POST)), "f")

    def step(self, o):
        cmd, slots = self.ctrl.step(o)
        if self.agent is None:
            return cmd, slots
        f = self.ctrl.base.forecast
        entered = self.when >= 0
        k = np.flatnonzero(entered & updated(o))
        if len(k):
            if np.any(self.received[k] >= 0):
                raise ValueError("duplicate update")
            self.post[k], self.x2[k] = posterior(o, f, k, self.prior[k])
            self.received[k] = np.rint(o.time[k] * 200).astype(int)
            self.gain[k] = self.agent.respond(self.x2[k])
            if not ((self.gain[k] >= 0) & (self.gain[k] <= 2)).all():
                raise ValueError("invalid gain")
        # Expiration cannot increase the number of exposures.
        slots[entered & o.eligible] = 0
        k = np.flatnonzero(event(o) & ~entered)
        if len(k):
            self.x1[k] = encode(o, f, slots, k)
            self.prior[k] = pack(o, f, k)
            self.when[k] = np.rint(o.time[k] * 200).astype(int)
            choice = np.asarray(self.agent.schedule(self.x1[k]))
            if (
                choice.shape != (len(k),)
                or choice.dtype.kind not in "iu"
                or not ((choice >= 0) & (choice < 6)).all()
            ):
                raise ValueError("invalid wait")
            self.slot[k] = choice
            slots[k] = choice
        controlled = (self.when >= 0) & o.active
        if controlled.any():
            cmd[controlled] = servo(o, self.prior, self.post, self.gain)[controlled]
        return cmd, slots


def live(e, agent):
    pilot = Pilot(e.n, agent)
    while (e.status == 0).any():
        e.step(*pilot.step(e.observe()))
    return pilot, terminal(e)


def saved(p, h):
    with np.load(ROOT / "choices" / f"{p}_{h}.npz", allow_pickle=False) as f:
        if tuple(f["methods"]) != METHODS or f["table"].item() != sha(file((p, h))):
            raise ValueError("stale policy output")
        return f["decision"]


def cases(h):
    parts = []
    decisions = []
    for p in PANELS:
        spec = design(p, h)
        b, a = read((p, h), sha(LOCK))
        # Four unconditional flights and one opportunity per service group.
        k = []
        for c in range(4):
            all_ids = np.flatnonzero(spec["codes"] == c)
            events = np.intersect1d(all_ids, a["row"])
            k.extend(all_ids[:4])
            if len(events):
                k.append(events[-1])
        # Include all premature first collisions and expired reservations in this cell.
        k.extend(a["row"][(a["front"] < 0) | (a["expired"].sum(1) > 0)])
        k = np.unique(k)
        pos = np.flatnonzero(np.isin(a["row"], k))
        subset = {name: v[pos] for name, v in a.items()}
        subset["row"] = np.searchsorted(k, a["row"][pos]) + sum(
            len(t[0]["keys"]) for t in parts
        )
        parts.append([part(spec, k), part(b, k), subset])
        decisions.append(saved(p, h)[:, :, :, pos])
    tables = [
        {key: np.concatenate([a[key] for a in items]) for key in items[0]}
        for items in zip(*parts)
    ]
    return (*tables, np.concatenate(decisions, 3))


def worker(job):
    torch.set_num_threads(1)
    h, cfg = job
    s, b, a, decisions = cases(h)
    e = fleet(**s)
    k = a["row"]
    sim = scene(a, e.path[k])
    out = []
    for m, seed in [(m, 0) for m in METHODS] + [
        (m, i) for m in ("joint", "ppo108", "schedule") for i in SEEDS[1:]
    ]:
        agent = None if m == "parent" else Policy(m, seed, cfg)
        pilot, v = live(e.take(np.arange(e.n)), agent)
        err = 0.0
        gain_err = 0.0
        archive = b
        expected = b
        if agent:
            j, g = decisions[METHODS.index(m), seed]
            j = j.astype(int)
            archive = full(b, a, sim, j, g)
            np.testing.assert_array_equal(np.flatnonzero(pilot.when >= 0), k)
            np.testing.assert_array_equal(pilot.when[k], a["start"])
            np.testing.assert_array_equal(pilot.slot[k], j)
            # Report the original batched-vs-live discrepancy. Verify the physics
            # with identical inputs separately, including the continuous gain.
            gain_err = float(np.max(np.abs(pilot.gain[k] - g)))
            expected = full(b, a, sim, j, pilot.gain[k])
            idx = np.arange(len(k)), j
            np.testing.assert_array_equal(pilot.received[k], a["post"][idx][:, 0])
            for actual, target in ((pilot.x1[k], a["x1"]), (pilot.x2[k], a["x2"][idx])):
                err = max(err, float(np.abs(actual - target).max()))
                np.testing.assert_allclose(actual, target, rtol=0, atol=2e-6)
        for field in METRICS:
            if field != "speed":
                np.testing.assert_array_equal(
                    v[field], archive[field], err_msg=str((m, seed, h, field))
                )
            np.testing.assert_allclose(
                v[field],
                expected[field],
                rtol=0,
                atol=1e-9 if field == "speed" else 0,
                err_msg=str((m, seed, h, field)),
            )
        out.append(
            dict(
                condition=h,
                arm=m,
                seed=seed,
                n=e.n,
                events=len(k) if agent else 0,
                gain_error=gain_err,
                archive_speed_error=np.max(np.abs(v["speed"] - archive["speed"])),
                max_feature_error=err,
                max_speed_error=np.max(np.abs(v["speed"] - expected["speed"])),
                mismatches=0,
            )
        )
        if m in ("parent", "geometry", "joint", "ppo108"):
            print(h, m, seed, "ok", flush=True)
    return out


def main(workers):
    if not LOCK.is_file():
        raise FileNotFoundError(LOCK)
    cfg = check()
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(worker, [(h, cfg) for h in LIMITS]))
    write("replay.csv", [r for block in results for r in block], ROOT)
    print(sum(r["n"] for block in results for r in block), "verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=3)
    main(p.parse_args().workers)
