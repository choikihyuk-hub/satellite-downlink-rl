"""학습이 끝난 모델과 규칙 기반 정책을 더 많은 에피소드, 또는 더 긴 에피소드로 다시 평가한다.

평가 1 (신뢰도): 1궤도 에피소드 100개 (환경 seed 10000~10099)
평가 2 (일반화): 3궤도 에피소드 20개 (환경 seed 10000~10019). 모델은 1궤도로만 학습했다.

예시:
    python evaluate_extended.py --policy maskable_ppo_baud4e6_seed0_shield70 --episodes 100 --orbits 1
    python evaluate_extended.py --policy improved_rule --episodes 20 --orbits 3

결과: results_v2/extended_eval/<정책 이름>_orbits<N>_episodes<M>.csv (episode_logger 형식)
"""

import argparse
import os

import numpy as np

from episode_logger import EpisodeLogger
from policies import BASELINE_POLICIES
from run_model import find_config, make_policy
from sat_env import ACTION_NAMES, ORBIT_PERIOD_SECONDS, make_env
from train import RESULTS_ROOT

EXTENDED_EVAL_DIRECTORY = os.path.abspath(os.path.join(RESULTS_ROOT, "extended_eval"))


def load_policy(policy_name: str):
    """random·규칙 기반 이름이면 그 함수를, 실행 이름이면 저장된 최종 모델을 불러온다."""
    if policy_name == "random":
        random_generator = np.random.default_rng(0)
        return lambda observation: int(random_generator.integers(len(ACTION_NAMES)))
    if policy_name in BASELINE_POLICIES:
        return BASELINE_POLICIES[policy_name]
    run_directory = os.path.join(RESULTS_ROOT, policy_name)
    model_path = os.path.join(run_directory, "q_table.npy")
    if not os.path.exists(model_path):
        model_path = os.path.join(run_directory, "model.zip")
    config = find_config(model_path)
    return make_policy(
        model_path,
        config["algo"],
        config.get("shield", False),
        config.get("shield_wheel_threshold", 0.8),
        config.get("shield_allow_charge", False),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", required=True, help="improved_rule, simple_rule, 또는 results_v2의 실행 폴더 이름")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--orbits", type=int, default=1)
    parser.add_argument("--first-seed", type=int, default=10_000)
    arguments = parser.parse_args()

    policy = load_policy(arguments.policy)
    csv_path = os.path.join(
        EXTENDED_EVAL_DIRECTORY, f"{arguments.policy}_orbits{arguments.orbits}_episodes{arguments.episodes}.csv"
    )
    env = EpisodeLogger(make_env(time_limit=arguments.orbits * ORBIT_PERIOD_SECONDS), csv_path)
    for episode_index in range(arguments.episodes):
        observation, info = env.reset(seed=arguments.first_seed + episode_index)
        done = False
        while not done:
            observation, reward, terminated, truncated, info = env.step(int(policy(observation)))
            done = terminated or truncated
    print(f"[{arguments.policy}] orbits={arguments.orbits} episodes={arguments.episodes} done -> {csv_path}", flush=True)


if __name__ == "__main__":
    main()
