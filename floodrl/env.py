"""Gate-and-pump control behind a coastal wall, as a partially observed MDP."""
from dataclasses import dataclass
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .storms import HOURS, LEADS, make_storm

GATE_LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)
ACTIONS = [(g, p) for p in (0, 1) for g in GATE_LEVELS]   # (gate opening, pump on)

SUBSTEPS = 12                 # 5-minute hydraulic sub-steps inside each 1-hour decision
FLOOD_LEVEL = 0.8             # interior level where damage starts [m]
MIN_LEVEL = -0.8              # pump intake level [m]
PUMP_COST = 0.02              # per pump-hour
GATE_MOVE_COST = 0.05         # per full gate stroke


@dataclass(frozen=True)
class Design:
    basin_area: float = 2.0e6   # m^2
    gate_area: float = 30.0     # m^2
    pump_capacity: float = 20.0  # m^3/s
    wall_crest: float = 3.0     # m
    wall_length: float = 500.0  # m


def hydraulics(level, sea0, sea1, inflow, gate, pump, d: Design):
    """Advance interior level by one hour. Accepts scalars or broadcastable arrays.

    Gate: orifice equation, flowing whichever way the head difference points
    (so an open gate during high sea lets water IN). Wall: broad-crested weir overtopping.
    Returns (new_level, backflow_volume_m3).
    """
    level = np.asarray(level, dtype=float)
    dt = 3600.0 / SUBSTEPS
    backflow = np.zeros_like(level)
    for k in range(SUBSTEPS):
        sea = sea0 + (sea1 - sea0) * (k + 0.5) / SUBSTEPS
        head = sea - level
        q = 0.6 * d.gate_area * gate * np.sqrt(2 * 9.81 * np.abs(head))
        # A sub-step cannot move more water than would equalize the two sides.
        gate_vol = np.sign(head) * np.minimum(q * dt, np.abs(head) * d.basin_area)
        overtop = 1.7 * d.wall_length * np.maximum(sea - d.wall_crest, 0.0) ** 1.5
        pumped = np.minimum(d.pump_capacity * pump * dt,
                            np.maximum(level - MIN_LEVEL, 0.0) * d.basin_area)
        level = level + (gate_vol + (inflow + overtop) * dt - pumped) / d.basin_area
        backflow = backflow + np.maximum(gate_vol, 0.0)
    return level, backflow


def hourly_cost(level, gate, prev_gate, pump):
    depth = np.maximum(level - FLOOD_LEVEL, 0.0)
    damage = depth + 4.0 * depth ** 2
    return damage + PUMP_COST * pump + GATE_MOVE_COST * np.abs(gate - prev_gate)


def unsafe_to_open(level, sea_now, sea_next_forecast):
    """Shield rule: no opening if the sea is (or is forecast to be) at or above the interior."""
    return max(sea_now, sea_next_forecast) >= level


class FloodGateEnv(gym.Env):
    """Observation: gauges plus forecasts. Reward: minus (damage + operating cost).

    shield=True overrides unsafe gate openings (safe RL by action shielding).
    storm_seeds: None -> a new random training storm each reset.
    """
    metadata = {"render_modes": []}

    def __init__(self, scenario="nominal", design=Design(), shield=False, storm_seeds=None):
        self.scenario, self.design, self.shield = scenario, design, shield
        self.storm_seeds = None if storm_seeds is None else list(storm_seeds)
        self._next = 0
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.observation_space = spaces.Box(-10, 10, (7 + 2 * len(LEADS),), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options and "storm_seed" in options:
            storm_seed = options["storm_seed"]
        elif self.storm_seeds is not None:
            storm_seed = self.storm_seeds[self._next % len(self.storm_seeds)]
            self._next += 1
        else:
            # Training storms use seeds >= 1e6, never overlapping validation/test seeds.
            storm_seed = int(self.np_random.integers(1_000_000, 2_000_000_000))
        self.storm = make_storm(storm_seed, self.scenario)
        self.t, self.level, self.gate, self.pump = 0, self.storm.start_level, 0.0, 0
        return self._obs(), {}

    def readings(self):
        """What an operator could see now: gauges plus forecasts."""
        i = min(self.t, HOURS - 1)
        s = self.storm
        return dict(level=float(self.level), sea=float(s.sea[self.t]), inflow=float(s.inflow[self.t]),
                    sea_fc=s.sea_forecast[i], inflow_fc=s.inflow_forecast[i],
                    gate=self.gate, pump=self.pump, t=self.t)

    def _obs(self):
        r = self.readings()
        obs = [r["level"], r["sea"] / 2, (r["sea"] - r["level"]) / 2, r["inflow"] / 50,
               r["gate"], r["pump"], r["t"] / HOURS,
               *(r["sea_fc"] / 2), *(r["inflow_fc"] / 50)]
        return np.clip(np.array(obs, dtype=np.float32), -10, 10)

    def step(self, action):
        gate, pump = ACTIONS[int(action)]
        r = self.readings()
        intervened = False
        if self.shield and gate > 0 and unsafe_to_open(r["level"], r["sea"], r["sea_fc"][0]):
            gate, intervened = 0.0, True

        s = self.storm
        level, backflow = hydraulics(self.level, s.sea[self.t], s.sea[self.t + 1],
                                     s.inflow[self.t], gate, pump, self.design)
        move = abs(gate - self.gate)
        cost = float(hourly_cost(level, gate, self.gate, pump))
        self.level, self.gate, self.pump = float(level), gate, pump
        self.t += 1
        info = dict(cost=cost, level=self.level, flooded=self.level > FLOOD_LEVEL,
                    pump=pump, gate_move=move, backflow=float(backflow), shielded=intervened)
        return self._obs(), -cost, self.t >= HOURS, False, info