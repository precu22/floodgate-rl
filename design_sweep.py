"""Outer loop, first step: how do gate and pump size change storm cost?

The rule is re-tuned for every design. The PPO policy is NOT retrained: it was trained on
the nominal design only, so its column shows how well it transfers.
"""
import csv
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from floodrl import FloodGateEnv, Design
from floodrl.controllers import make_forecast_rule, tune_rule, rollout

TEST = range(20_000, 20_100)

Path("results").mkdir(exist_ok=True)
models = [PPO.load(f"runs/ppo_seed{s}/best", device="cpu") for s in (0, 1, 2)]
rows = []
for scenario in ("nominal", "sea_level_rise"):
    for gate in (15, 30, 60):
        for pump in (10, 20, 40):
            d = Design(gate_area=gate, pump_capacity=pump)
            env = FloodGateEnv(scenario, d)
            rule = make_forecast_rule(**tune_rule(d, range(10_000, 10_100), scenario))
            rule_cost = np.mean([rollout(env, rule, s)["cost"] for s in TEST])
            ppo_cost = np.mean([rollout(env, lambda e: int(m.predict(e._obs(), deterministic=True)[0]), s)["cost"]
                                for m in models for s in TEST])
            rows.append(dict(scenario=scenario, gate_area_m2=gate, pump_m3s=pump,
                             retuned_rule_cost=round(float(rule_cost), 3),
                             ppo_not_retrained_cost=round(float(ppo_cost), 3)))
            print(rows[-1], flush=True)
with open("results/design_sweep.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys())
    w.writeheader()
    w.writerows(rows)