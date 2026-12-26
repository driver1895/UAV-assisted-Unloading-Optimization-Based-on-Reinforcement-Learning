"""Paired closed-loop probes for the B0 controller at a pre-action snapshot."""

from copy import deepcopy


def probe(sim, policy, missed=8, horizon_s=1.5):
    """Return four rollouts without advancing the caller or sharing planner memory."""
    hz = sim.cfg.policy_hz
    horizon = round(hz * horizon_s)
    if hz % 4 or horizon_s < 0.25 or abs(horizon / hz - horizon_s) > 1e-9:
        raise ValueError("Intervention and horizon must align with policy ticks")
    if sim.outcome or any(d > sim.decisions for d in sim.drops):
        raise ValueError("Start at a live decision without other future interventions")
    if sim.cfg.jitter_ms or sim.cfg.delay_ms * hz > 1000:
        raise ValueError("Probe assumes a warmed constant latency up to one period")
    if sim.obs.age < 0:
        raise ValueError("Wait for first frame")
    outputs = {}
    for name, count, scale in (
        ("N1", 0, 1.0),
        ("N2", 0, 0.5),
        ("B1", missed, 1.0),
        ("B2", missed, 0.5),
    ):
        env, controller = sim.fork(count), deepcopy(policy)
        trace = []
        for i in range(horizon):
            action = controller.act(env.obs).copy()
            if i < hz // 4:
                action[:3] *= scale
            trace.append(
                dict(
                    tick=env.tick,
                    action=action.tolist(),
                    frame=env.queue.latest.number,
                    age=env.obs.age,
                )
            )
            env.step(action)
            if env.outcome:
                break
        outputs[name] = dict(
            trace=trace,
            end_tick=env.tick,
            pos=env.pos.tolist(),
            outcome=env.outcome or "horizon",
        )
    return outputs
