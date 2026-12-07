"""Stable-Baselines3 호환 확인: check_env 후 PPO와 DQN을 짧게 학습해 본다."""

import time

from stable_baselines3 import DQN, PPO
from stable_baselines3.common.env_checker import check_env

from sat_env import make_env

if __name__ == "__main__":
    env = make_env()
    check_env(env.unwrapped, warn=True)
    print("check_env passed")

    for algorithm_class in [PPO, DQN]:
        model = algorithm_class("MlpPolicy", make_env(), verbose=0, seed=0)
        start_time = time.time()
        model.learn(total_timesteps=2048)
        elapsed_seconds = time.time() - start_time
        print(
            f"{algorithm_class.__name__}: 2048 steps in {elapsed_seconds:.1f}s "
            f"({2048 / elapsed_seconds:.1f} steps/s)"
        )
