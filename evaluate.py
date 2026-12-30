"""Compare all controllers on held-out storms and make figures."""
import csv, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO, DQN

from floodrl import FloodGateEnv, Design, SCENARIOS
from floodrl.controllers import simple_rule, make_forecast_rule, tune_rule, rollout, perfect_forecast_dp
from floodrl.env import FLOOD_LEVEL, PUMP_COST, GATE_MOVE_COST

TEST_SEEDS = range(20_000, 20_300)
RUN_SEEDS = (0, 1, 2)
OUT = Path("results")
# (label, colour); order and colour are the same in every figure
STYLE = {"simple_rule": ("Simple rule", "#257de0"), "forecast_rule": ("Tuned forecast rule", "#f47230"),
         "dqn": ("DQN", "#00b894"), "ppo": ("PPO", "#f2a600"), "ppo_shield": ("PPO + shield", "#ee7fac")}


def load(name, seed):
    cls = DQN if name == "dqn" else PPO
    model = cls.load(f"runs/{name}_seed{seed}/best", device="cpu")
    return lambda env: int(model.predict(env._obs(), deterministic=True)[0])


def main():
    OUT.mkdir(exist_ok=True)
    print("Tuning the rule baseline...", flush=True)
    rule_params = tune_rule(Design(), range(10_000, 10_100))
    (OUT / "tuned_rule.json").write_text(json.dumps(rule_params))
    tuned = make_forecast_rule(**rule_params)
    # name -> list of (controller, shielded_env), one per training seed
    methods = {"simple_rule": [(simple_rule, False)], "forecast_rule": [(tuned, False)],
               "dqn": [(load("dqn", s), False) for s in RUN_SEEDS],
               "ppo": [(load("ppo", s), False) for s in RUN_SEEDS],
               "ppo_shield": [(load("ppo_shield", s), True) for s in RUN_SEEDS],
               "ppo_shield_added_at_test": [(load("ppo", s), True) for s in RUN_SEEDS]}

    rows, per_storm = [], {}
    rng = np.random.default_rng(0)
    for scenario in SCENARIOS:
        results = {}
        for name, members in methods.items():
            results[name] = [[rollout(FloodGateEnv(scenario, shield=sh), c, s) for s in TEST_SEEDS]
                             for c, sh in members]
        dp_env = FloodGateEnv(scenario)
        results["perfect_forecast_dp"] = [[rollout(dp_env, perfect_forecast_dp(dp_env, s), s)
                                           for s in TEST_SEEDS]]
        rule_cost = np.array([r["cost"] for r in results["forecast_rule"][0]])
        for name, runs in results.items():
            arr = {k: np.array([[r[k] for r in run] for run in runs], float) for k in runs[0][0]}
            cost = arr["cost"].mean(0)          # per storm, averaged over training seeds
            per_storm[scenario, name] = cost
            diff = cost - rule_cost             # paired: same storms
            boot = diff[rng.integers(0, len(diff), (5000, len(diff)))].mean(1)
            rows.append(dict(
                scenario=scenario, controller=name, mean_cost=cost.mean(),
                seed_std=arr["cost"].mean(1).std(), median_cost=np.median(cost),
                p95_cost=np.percentile(cost, 95), diff_vs_forecast_rule=diff.mean(),
                flood_damage=cost.mean() - PUMP_COST * arr["pump_hours"].mean()
                - GATE_MOVE_COST * arr["gate_travel"].mean(),
                diff_ci_low=np.percentile(boot, 2.5), diff_ci_high=np.percentile(boot, 97.5),
                **{k: arr[k].mean() for k in arr if k != "cost"}))
        print(scenario, {r["controller"]: round(float(r["mean_cost"]), 2)
                         for r in rows if r["scenario"] == scenario}, flush=True)

    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows({k: (round(float(v), 3) if not isinstance(v, str) else v) for k, v in r.items()}
                    for r in rows)

    plot_curves()
    plot_bars(rows)
    plot_storm(tuned, per_storm)


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)


def plot_curves():
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name in ("dqn", "ppo", "ppo_shield"):
        data = [np.genfromtxt(f"runs/{name}_seed{s}/curve.csv", delimiter=",", names=True) for s in RUN_SEEDS]
        n = min(len(d) for d in data)
        x = data[0]["step"][1:n]
        y = np.stack([d["val_mean_cost"][1:n] for d in data])
        label, color = STYLE[name]
        ax.plot(x, y.mean(0), color=color, lw=2, label=label)
        ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.18, lw=0)
    ax.set(yscale="log", xlabel="Training steps", ylabel="Mean cost per validation storm (log)",
           title="Learning curves (line: mean of 3 seeds, band: min to max)")
    clean(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "learning_curves.png", dpi=160)


def plot_bars(rows):
    names = list(STYLE) + ["perfect_forecast_dp"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, scenario in zip(axes.flat, SCENARIOS):
        vals = [next(r["mean_cost"] for r in rows if r["scenario"] == scenario and r["controller"] == n)
                for n in names]
        labels = [STYLE[n][0] if n in STYLE else "Perfect forecast (reference)" for n in names]
        colors = [STYLE[n][1] if n in STYLE else "#9c9c9c" for n in names]
        y = np.arange(len(names))
        ax.barh(y, vals, color=colors, height=0.7)
        for yi, v in zip(y, vals):
            ax.text(v, yi, f" {v:.2f}", va="center", fontsize=8, color="#191919")
        ax.set_yticks(y, labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, max(vals) * 1.18)
        ax.set_title(scenario.replace("_", " "), fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Mean cost per unseen test storm (lower is better; note each panel's own scale)")
    fig.tight_layout()
    fig.savefig(OUT / "scenario_comparison.png", dpi=160)


def plot_storm(tuned, per_storm):
    # A hard storm chosen by rule (90th percentile of tuned-rule cost), not a hand-picked win.
    cost = per_storm["nominal", "forecast_rule"]
    seed = TEST_SEEDS[int(np.argsort(cost)[int(0.9 * len(cost))])]
    traces = {}
    for name, ctrl in (("forecast_rule", tuned), ("ppo", load("ppo", 0))):
        env = FloodGateEnv()
        env.reset(options={"storm_seed": seed})
        tr, done = dict(level=[env.level], gate=[], pump=[]), False
        while not done:
            _, _, done, _, _ = env.step(ctrl(env))
            tr["level"].append(env.level)
            tr["gate"].append(env.gate)
            tr["pump"].append(env.pump)
        traces[name] = tr
    s = env.storm
    t = np.arange(73)
    fig, ax = plt.subplots(4, 1, figsize=(9, 9), sharex=True,
                           gridspec_kw=dict(height_ratios=[1.3, 2, 1, 1]))
    ax[0].plot(t, s.inflow[:73], color="#666666", lw=2)
    ax[0].set_ylabel("Inflow (m³/s)")
    ax[1].plot(t, s.sea[:73], color="#666666", lw=1.5, ls="--", label="Sea level")
    ax[1].axhline(FLOOD_LEVEL, color="#ec4647", lw=1, label="Flood threshold")
    for name, tr in traces.items():
        label, color = STYLE[name]
        ax[1].plot(t, tr["level"], color=color, lw=2, label=f"Interior: {label}")
        ax[2].step(t[:-1], tr["gate"], where="post", color=color, lw=2)
        ax[3].step(t[:-1], tr["pump"], where="post", color=color, lw=2)
    ax[1].set_ylabel("Level (m)")
    ax[1].legend(frameon=False, fontsize=8, ncol=2)
    ax[2].set_ylabel("Gate opening")
    ax[3].set_ylabel("Pump on")
    ax[3].set_xlabel("Hour")
    for a in ax:
        clean(a)
    ax[0].set_title(f"One hard nominal test storm (seed {seed}), PPO seed 0")
    fig.tight_layout()
    fig.savefig(OUT / "example_storm.png", dpi=160)


if __name__ == "__main__":
    main()