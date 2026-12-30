"""3 algorithms x 3 seeds. Set JOBS to change how many run at once."""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

runs = [["--algo", algo, *flags, "--seed", str(seed)]
        for seed in (0, 1, 2)
        for algo, flags in (("ppo", []), ("ppo", ["--shield"]), ("dqn", []))]
env = {**os.environ, "OMP_NUM_THREADS": "1"}

with ThreadPoolExecutor(int(os.environ.get("JOBS", "4"))) as pool:
    codes = list(pool.map(
        lambda r: subprocess.run([sys.executable, "train.py", *r], env=env).returncode, runs))

if any(codes):
    sys.exit("Some runs failed; see the messages above.")
print("All 9 runs finished.")