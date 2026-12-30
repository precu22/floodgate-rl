"""Train PPO or DQN on randomly generated nominal storms.

python train.py --algo ppo --seed 0 [--shield]
"""
import argparse, csv, json, time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO, DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

from floodrl import FloodGateEnv
from floodrl.controllers import rollout

VAL_SEEDS = range(10_000, 10_100)   # model selection only; test seeds are different


class Validate(BaseCallback):
    """Periodically score the greedy policy on fixed validation storms; keep the best."""
    def __init__(self, path, shield, every=25_000):
        super().__init__()
        self.path, self.every, self.next, self.best = path, every, 0, np.inf
        self.env = FloodGateEnv(shield=shield)
        self.rows = []

    def _on_step(self):
        if self.num_timesteps >= self.next:
            self.next += self.every
            ctrl = lambda e: int(self.model.predict(e._obs(), deterministic=True)[0])
            costs = [rollout(self.env, ctrl, s)["cost"] for s in VAL_SEEDS]
            self.rows.append((self.num_timesteps, float(np.mean(costs)), float(np.median(costs))))
            print(self.path.name, self.num_timesteps, round(float(np.mean(costs)), 3), flush=True)
            if np.mean(costs) < self.best:
                self.best = np.mean(costs)
                self.model.save(self.path / "best")
            with open(self.path / "curve.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["step", "val_mean_cost", "val_median_cost"])
                w.writerows(self.rows)
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["ppo", "dqn"], default="ppo")
    ap.add_argument("--shield", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1_000_000)
    args = ap.parse_args()
    torch.set_num_threads(1)

    name = f"{args.algo}{'_shield' if args.shield else ''}_seed{args.seed}"
    path = Path("runs") / name
    path.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    make = lambda: FloodGateEnv(shield=args.shield)

    if args.algo == "ppo":
        venv = VecNormalize(make_vec_env(make, n_envs=8, seed=args.seed),
                            norm_obs=False, norm_reward=True, gamma=0.995)
        model = PPO("MlpPolicy", venv, seed=args.seed, gamma=0.995, gae_lambda=0.97,
                    n_steps=576, batch_size=256, n_epochs=8, ent_coef=0.01,
                    learning_rate=lambda f: 3e-4 * f + 3e-5,
                    policy_kwargs=dict(net_arch=[128, 128]), device="cpu")
    else:
        venv = make_vec_env(lambda: gym.wrappers.TransformReward(make(), lambda r: 0.1 * r),
                            n_envs=1, seed=args.seed)
        model = DQN("MlpPolicy", venv, seed=args.seed, gamma=0.995, learning_rate=2.5e-4,
                    buffer_size=200_000, learning_starts=10_000, batch_size=128,
                    train_freq=4, target_update_interval=5_000,
                    exploration_fraction=0.3, exploration_final_eps=0.05,
                    policy_kwargs=dict(net_arch=[128, 128]), device="cpu")

    model.learn(args.steps, callback=Validate(path, args.shield))
    (path / "done.json").write_text(json.dumps(
        {**vars(args), "minutes": round((time.time() - t0) / 60, 1)}))


if __name__ == "__main__":
    main()