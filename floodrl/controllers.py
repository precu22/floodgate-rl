"""Non-learning controllers. Each is a function env -> action index."""
import itertools
import numpy as np

from .env import ACTIONS, FloodGateEnv, hydraulics, hourly_cost, GATE_LEVELS
from .storms import HOURS


def act(gate, pump):
    return ACTIONS.index((gate, int(pump)))


def simple_rule(env):
    """Drain by gravity when inside is higher than sea; pump above 0.2 m."""
    r = env.readings()
    return act(1.0 if r["level"] > r["sea"] else 0.0, r["level"] > 0.2)


def make_forecast_rule(margin, pump_on, pre_level, trigger):
    """Rule with look-ahead: close early if the sea is about to rise, and pump the basin
    down further when a large inflow is forecast."""
    def rule(env):
        r = env.readings()
        gate = 1.0 if r["level"] - max(r["sea"], r["sea_fc"][0]) > margin else 0.0
        target = pre_level if np.max(r["inflow_fc"]) > trigger else pump_on
        return act(gate, r["level"] > target)
    return rule


RULE_GRID = dict(margin=(0.0, 0.05, 0.15), pump_on=(0.0, 0.2, 0.4, 0.6, 0.7),
                 pre_level=(-0.6, -0.3, 0.0), trigger=(25, 40, 50, 60))


def rollout(env, controller, storm_seed):
    """Run one storm and return summary metrics."""
    env.reset(options={"storm_seed": storm_seed})
    totals = dict(cost=0.0, flood_hours=0, peak_level=env.level, pump_hours=0,
                  gate_travel=0.0, backflow_m3=0.0, shield_overrides=0)
    done = False
    while not done:
        _, _, done, _, info = env.step(controller(env))
        totals["cost"] += info["cost"]
        totals["flood_hours"] += info["flooded"]
        totals["peak_level"] = max(totals["peak_level"], info["level"])
        totals["pump_hours"] += info["pump"]
        totals["gate_travel"] += info["gate_move"]
        totals["backflow_m3"] += info["backflow"]
        totals["shield_overrides"] += info["shielded"]
    return totals


def tune_rule(design, seeds, scenario="nominal"):
    """Grid-search the forecast rule on tuning storms (never the test storms)."""
    env = FloodGateEnv(scenario=scenario, design=design)
    best = None
    for values in itertools.product(*RULE_GRID.values()):
        params = dict(zip(RULE_GRID, values))
        ctrl = make_forecast_rule(**params)
        cost = np.mean([rollout(env, ctrl, s)["cost"] for s in seeds])
        if best is None or cost < best[0]:
            best = (cost, params)
    return best[1]


def perfect_forecast_dp(env, storm_seed, grid=np.linspace(-0.8, 5.0, 291)):
    """Dynamic programming with the TRUE future storm. Not deployable: it is a reference
    showing roughly how low the cost could go (approximate because the level is gridded)."""
    env.reset(options={"storm_seed": storm_seed})
    s, d = env.storm, env.design
    gates = np.array([a[0] for a in ACTIONS])
    pumps = np.array([a[1] for a in ACTIONS])
    prev = np.array(GATE_LEVELS)
    V = np.zeros((HOURS + 1, len(prev), len(grid)))   # cost-to-go
    for t in range(HOURS - 1, -1, -1):
        nxt, _ = hydraulics(grid[None, :], s.sea[t], s.sea[t + 1], s.inflow[t],
                            gates[:, None], pumps[:, None], d)
        future = np.stack([np.interp(nxt[a], grid, V[t + 1, GATE_LEVELS.index(gates[a])])
                           for a in range(len(ACTIONS))])
        for i, g_prev in enumerate(prev):
            V[t, i] = (hourly_cost(nxt, gates[:, None], g_prev, pumps[:, None]) + future).min(0)

    def controller(e):
        nxt, _ = hydraulics(e.level, s.sea[e.t], s.sea[e.t + 1], s.inflow[e.t], gates, pumps, d)
        q = [hourly_cost(nxt[a], gates[a], e.gate, pumps[a])
             + np.interp(nxt[a], grid, V[e.t + 1, GATE_LEVELS.index(gates[a])])
             for a in range(len(ACTIONS))]
        return int(np.argmin(q))
    return controller