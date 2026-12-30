"""Test the already-trained controllers on Hurricane Harvey (August 2017). No retraining.

Data files in data/: river.txt (USGS 08073700), sea.csv (NOAA 8770613), rain.csv (Open-Meteo).
Choices fixed before seeing any controller results are marked FIXED.
"""
import csv, json
from datetime import datetime, timedelta

import matplotlib.pyplot as plt
import numpy as np

from evaluate import load, clean, STYLE, RUN_SEEDS, OUT
from floodrl import FloodGateEnv
from floodrl.controllers import simple_rule, make_forecast_rule, rollout, perfect_forecast_dp
from floodrl.env import FLOOD_LEVEL, PUMP_COST, GATE_MOVE_COST
from floodrl.storms import Storm, HOURS, LEADS, PAD

RIVER_PEAK = 45.0     # FIXED: river peak after scaling [m^3/s], top of the nominal range
START_LEVEL = 0.2     # FIXED: middle of the training range [m]
NOISE_SEEDS = range(50)   # 50 different sets of simulated forecast errors


def read_river():
    """Hourly mean flow in m^3/s, keyed by UTC hour."""
    with open("data/river.txt") as f:
        lines = [l.rstrip("\n").split("\t") for l in f if l.strip() and not l.startswith("#")]
    header, rows = lines[0], lines[2:]          # lines[1] describes column widths
    value_col = next(i for i, name in enumerate(header) if name.endswith("_00060"))
    hours = {}
    for r in rows:
        try:
            flow = float(r[value_col]) * 0.0283168     # ft^3/s -> m^3/s
        except ValueError:
            continue
        offset = {"CDT": 5, "CST": 6}[r[header.index("tz_cd")]]
        t = datetime.strptime(r[header.index("datetime")], "%Y-%m-%d %H:%M") + timedelta(hours=offset)
        hours.setdefault(t.replace(minute=0), []).append(flow)
    return {t: float(np.mean(v)) for t, v in hours.items()}


def read_sea():
    """Water level in m above mean sea level, keyed by UTC hour."""
    with open("data/sea.csv") as f:
        reader = csv.reader(f)
        next(reader)
        return {datetime.strptime(r[0], "%Y-%m-%d %H:%M"): float(r[1]) for r in reader if r and r[1]}


def read_rain():
    """Rain in mm for the hour STARTING at each key (the file labels the hour's end)."""
    out = {}
    with open("data/rain.csv") as f:
        for line in f:
            if line.startswith("20"):
                time, mm = line.strip().split(",")
                out[datetime.strptime(time, "%Y-%m-%dT%H:%M") - timedelta(hours=1)] = float(mm)
    return out


def load_window():
    river, sea, rain = read_river(), read_sea(), read_rain()
    n = HOURS + PAD                      # 72 hours plus room for the forecasts
    best = None
    for start in sorted(river):
        times = [start + timedelta(hours=h) for h in range(n)]
        if all(t in river and t in sea and t in rain for t in times):
            total = sum(rain[t] for t in times[:HOURS])   # FIXED: rainiest 72 hours
            if best is None or total > best[0]:
                best = (total, times)
    if best is None:
        raise SystemExit("No complete window found: check that the data files overlap.")
    times = best[1]
    q = np.array([river[t] for t in times])
    mm = np.array([rain[t] for t in times])
    level = np.array([sea[t] for t in times])
    print(f"Window starts {times[0]} UTC")
    print(f"Observed peaks: sea {level.max():.2f} m, rain {mm.max():.1f} mm/h, river {q.max():.0f} m^3/s")
    river_q = q * RIVER_PEAK / q.max()             # scaled to the small basin
    rain_q = 0.7 * (mm / 1000 / 3600) * 6e6        # same runoff formula as the simulator
    return level, rain_q + river_q


SEA, INFLOW = load_window()


def real_storm(noise_seed):
    """Observed conditions plus the same forecast-error model used in training."""
    rng = np.random.default_rng(noise_seed)
    sea_fc = np.zeros((HOURS, len(LEADS)))
    in_fc = np.zeros((HOURS, len(LEADS)))
    for j, lead in enumerate(LEADS):
        sea_fc[:, j] = SEA[lead:lead + HOURS] + rng.normal(0, 0.05 * np.sqrt(lead), HOURS)
        in_fc[:, j] = INFLOW[lead:lead + HOURS] * np.exp(rng.normal(0, 0.12 * np.sqrt(lead), HOURS))
    return Storm(SEA, INFLOW, sea_fc, in_fc, START_LEVEL)


class RealStormEnv(FloodGateEnv):
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.storm = real_storm(options["storm_seed"])
        self.level = self.storm.start_level
        return self._obs(), {}


def main():
    OUT.mkdir(exist_ok=True)
    tuned = make_forecast_rule(**json.loads((OUT / "tuned_rule.json").read_text()))
    methods = {
        "simple_rule": [(simple_rule, False)],
        "forecast_rule": [(tuned, False)],
        "dqn": [(load("dqn", s), False) for s in RUN_SEEDS],
        "ppo": [(load("ppo", s), False) for s in RUN_SEEDS],
        "ppo_shield": [(load("ppo_shield", s), True) for s in RUN_SEEDS],
    }
    results = {name: [rollout(RealStormEnv(shield=sh), c, s) for c, sh in members for s in NOISE_SEEDS]
               for name, members in methods.items()}
    env = RealStormEnv()   # the DP reference sees the truth, so one noise seed is enough
    results["perfect_forecast_dp"] = [rollout(env, perfect_forecast_dp(env, 0), 0)]

    rows = []
    for name, runs in results.items():
        mean = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
        damage = mean["cost"] - PUMP_COST * mean["pump_hours"] - GATE_MOVE_COST * mean["gate_travel"]
        rows.append(dict(controller=name, cost=round(mean["cost"], 3), flood_damage=round(damage, 3),
                         flood_hours=round(mean["flood_hours"], 2), peak_level=round(mean["peak_level"], 3),
                         backflow_m3=round(mean["backflow_m3"])))
        print(rows[-1])
    with open(OUT / "harvey_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    t = np.arange(HOURS + 1)
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw=dict(height_ratios=[1, 2]))
    ax[0].plot(t, INFLOW[:HOURS + 1], color="#666666", lw=2)
    ax[0].set_ylabel("Inflow (m³/s)")
    ax[0].set_title("Hurricane Harvey forcing (river scaled), one forecast-noise sample")
    ax[1].plot(t, SEA[:HOURS + 1], color="#666666", lw=1.5, ls="--", label="Sea level")
    ax[1].axhline(FLOOD_LEVEL, color="#ec4647", lw=1, label="Flood threshold")
    for name in ("forecast_rule", "ppo", "ppo_shield"):
        ctrl, shield = methods[name][0]
        env = RealStormEnv(shield=shield)
        env.reset(options={"storm_seed": 0})
        levels, done = [env.level], False
        while not done:
            _, _, done, _, _ = env.step(ctrl(env))
            levels.append(env.level)
        label, color = STYLE[name]
        ax[1].plot(t, levels, color=color, lw=2, label=label)
    ax[1].set_ylabel("Level (m)")
    ax[1].set_xlabel("Hour")
    ax[1].legend(frameon=False, fontsize=8, ncol=2)
    for a in ax:
        clean(a)
    fig.tight_layout()
    fig.savefig(OUT / "harvey.png", dpi=160)


if __name__ == "__main__":
    main()