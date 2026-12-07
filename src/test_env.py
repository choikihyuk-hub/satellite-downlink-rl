"""환경 동작 확인: random / 규칙 기반 agent를 몇 에피소드씩 실행하고 실패 원인을 출력한다.

예시: python test_env.py 5
"""

import sys
import time

import numpy as np

from episode_logger import FAILURE_BATTERY, FAILURE_WHEEL
from policies import BASELINE_POLICIES
from sat_env import ACTION_NAMES, BATTERY_INDEX, STORAGE_INDEX, WHEEL_SPEED_INDICES, make_env


def failure_cause_name(env) -> str:
    dynamics = env.unwrapped.satellite.dynamics
    if not dynamics.battery_valid():
        return "battery"
    if not dynamics.rw_speeds_valid():
        return "wheel"
    return "other"


def run_episode(env, policy_name: str, seed: int) -> None:
    observation, info = env.reset(seed=seed)
    if seed == 0 and policy_name == "random":
        print("observation_space:", env.observation_space)
        print("action_space:", env.action_space)
        print("first observation:", np.round(observation, 3))
    policy_function = BASELINE_POLICIES.get(policy_name)
    total_reward, step_count = 0.0, 0
    action_counts = {action_name: 0 for action_name in ACTION_NAMES}
    start_time = time.time()
    terminated = truncated = False
    while not (terminated or truncated):
        action = env.action_space.sample() if policy_function is None else policy_function(observation)
        action_counts[ACTION_NAMES[action]] += 1
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        step_count += 1
    elapsed_seconds = time.time() - start_time
    result = f"FAILED({failure_cause_name(env)})" if terminated else "ok"
    print(
        f"[{policy_name:13s} seed={seed}] reward={total_reward:7.1f} steps={step_count:3d} {result:16s} "
        f"storage={observation[STORAGE_INDEX]:.2f} battery={observation[BATTERY_INDEX]:.2f} "
        f"wheel={np.max(np.abs(observation[WHEEL_SPEED_INDICES])):.2f} "
        f"actions={action_counts} ({step_count / elapsed_seconds:.0f} steps/s)"
    )


if __name__ == "__main__":
    episode_count = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    env = make_env()
    for policy_name in ["random", *BASELINE_POLICIES.keys()]:
        for seed in range(episode_count):
            run_episode(env, policy_name, seed)
