"""Random / 규칙 기반 정책을 RL 평가와 같은 seed(10000번대)로 평가한다.

예시:
    python evaluate_baselines.py --baud-rate 4e6 --episodes 20
결과: results/<policy>_baud<rate>/eval_episodes.csv
"""

import argparse
import os

from episode_logger import EpisodeLogger
from policies import BASELINE_POLICIES
from sat_env import make_env
from train import RESULTS_ROOT


def evaluate_policy(policy_name: str, baud_rate: float, episode_count: int) -> None:
    run_name = f"{policy_name}_baud{baud_rate:.0e}".replace("+0", "").replace("+", "")
    csv_path = os.path.abspath(os.path.join(RESULTS_ROOT, run_name, "eval_episodes.csv"))
    env = EpisodeLogger(make_env(transmitter_baud_rate=baud_rate), csv_path)
    policy_function = BASELINE_POLICIES.get(policy_name)
    for episode_index in range(episode_count):
        observation, info = env.reset(seed=10_000 + episode_index)
        done = False
        while not done:
            if policy_function is None:  # random
                action = env.action_space.sample()
            else:
                action = policy_function(observation)
            observation, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
    print(f"[{run_name}] evaluation done ({episode_count} episodes)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baud-rate", type=float, default=4e6)
    parser.add_argument("--episodes", type=int, default=20)
    arguments = parser.parse_args()
    for policy_name in ["random", *BASELINE_POLICIES.keys()]:
        evaluate_policy(policy_name, arguments.baud_rate, arguments.episodes)
