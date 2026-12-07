"""저장된 모델(최종 모델 또는 체크포인트)을 불러와 에피소드를 실행하고 결과를 출력한다.

예시:
    python run_model.py ../results_v2/ppo_baud4e6_seed0/model.zip
    python run_model.py ../results_v2/maskable_ppo_baud4e6_seed0/checkpoints/model_40000_steps.zip --episodes 5
    python run_model.py ../results_v2/q_learning_baud4e6_seed0/q_table.npy
    python run_model.py ../results_v2/dqn_baud4e6_seed1/model.zip --verbose   # 스텝별 행동 출력
"""

import argparse
import json
import os

import numpy as np
from sb3_contrib import MaskablePPO
from stable_baselines3 import A2C, DQN, PPO

from q_learning import discretize
from sat_env import (
    ACTION_NAMES,
    BATTERY_INDEX,
    GROUND_STATION_OPEN_INDEX,
    OVER_LAND_INDEX,
    STORAGE_INDEX,
    WHEEL_SPEED_INDICES,
    compute_action_mask,
    make_env,
)

ALGORITHM_CLASSES = {"ppo": PPO, "dqn": DQN, "a2c": A2C, "maskable_ppo": MaskablePPO}


def find_config(model_path: str) -> dict:
    """model 파일 또는 checkpoints/ 안의 파일에서 위로 올라가며 config.json을 찾는다."""
    directory = os.path.dirname(os.path.abspath(model_path))
    for _ in range(2):
        config_path = os.path.join(directory, "config.json")
        if os.path.exists(config_path):
            with open(config_path) as config_file:
                return json.load(config_file)
        directory = os.path.dirname(directory)
    raise FileNotFoundError(f"config.json not found near {model_path}")


def make_policy(
    model_path: str,
    algorithm_name: str,
    use_shield: bool = False,
    shield_wheel_threshold: float = 0.8,
    shield_allow_charge: bool = False,
):
    """observation → action 함수를 돌려준다."""
    if algorithm_name == "q_learning":
        q_table = np.load(model_path)
        return lambda observation: int(np.argmax(q_table[discretize(observation)]))
    model = ALGORITHM_CLASSES[algorithm_name].load(model_path)
    if algorithm_name == "maskable_ppo":
        return lambda observation: int(
            model.predict(
                observation,
                deterministic=True,
                action_masks=compute_action_mask(
                    observation, use_shield, shield_wheel_threshold, shield_allow_charge
                ),
            )[0]
        )
    return lambda observation: int(model.predict(observation, deterministic=True)[0])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_path")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20_000, help="첫 에피소드의 환경 seed")
    parser.add_argument("--verbose", action="store_true")
    arguments = parser.parse_args()

    config = find_config(arguments.model_path)
    policy = make_policy(
        arguments.model_path,
        config["algo"],
        config.get("shield", False),
        config.get("shield_wheel_threshold", 0.8),
        config.get("shield_allow_charge", False),
    )
    env = make_env(transmitter_baud_rate=config["baud_rate"])
    print(f"model: {arguments.model_path} ({config['algo']}, baud rate {config['baud_rate']:.0e})")

    episode_rewards = []
    for episode_index in range(arguments.episodes):
        observation, info = env.reset(seed=arguments.seed + episode_index)
        total_reward, step_index = 0.0, 0
        action_counts = {action_name: 0 for action_name in ACTION_NAMES}
        terminated = truncated = False
        while not (terminated or truncated):
            action = policy(observation)
            action_counts[ACTION_NAMES[action]] += 1
            if arguments.verbose:
                print(
                    f"  t={step_index * 60:5d}s storage={observation[STORAGE_INDEX]:.2f} "
                    f"battery={observation[BATTERY_INDEX]:.2f} "
                    f"wheel={np.max(np.abs(observation[WHEEL_SPEED_INDICES])):.2f} "
                    f"land={int(observation[OVER_LAND_INDEX])} "
                    f"gs_open={observation[GROUND_STATION_OPEN_INDEX]:+.3f} -> {ACTION_NAMES[action]}"
                )
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            step_index += 1
        episode_rewards.append(total_reward)
        result = "FAILED" if terminated else "ok"
        print(f"episode {episode_index}: reward={total_reward:7.2f} steps={step_index} {result} actions={action_counts}")
    print(f"mean reward over {arguments.episodes} episodes: {np.mean(episode_rewards):.2f}")


if __name__ == "__main__":
    main()
