"""Tabular Q-learning (6·7강) — 연속 observation을 구간으로 나눠 표(Q-table)로 학습한다.

예시:
    python q_learning.py --seed 0 --timesteps 100000

결과 (results_v2/q_learning_baud<rate>_seed<N>/):
    train_episodes.csv / eval_episodes.csv   (train.py와 같은 형식)
    checkpoints/q_table_<N>_steps.npy        중간 Q-table
    q_table.npy                              최종 Q-table
    config.json

상태 이산화 (총 4 × 3 × 3 × 2 × 2 × 3 × 2 = 864 상태):
    저장 공간 4구간, 배터리 3구간, 반작용휠 최대 속도 3구간, 지금 육지 위 2,
    앞으로 10분 육지 비율 2구간, 지상국 상태 3 (교신 중 / 10분 안에 교신 / 멀었음), 일식 중 2
"""

import argparse
import json
import os
import time

import numpy as np

from episode_logger import EpisodeLogger
from sat_env import (
    ACTION_NAMES,
    BATTERY_INDEX,
    ECLIPSE_END_INDEX,
    ECLIPSE_START_INDEX,
    GROUND_STATION_CLOSE_INDEX,
    GROUND_STATION_OPEN_INDEX,
    LAND_AHEAD_INDEX,
    ORBIT_PERIOD_SECONDS,
    OVER_LAND_INDEX,
    STORAGE_INDEX,
    WHEEL_SPEED_INDICES,
    make_env,
)
from train import RESULTS_ROOT

STORAGE_BIN_EDGES = [0.25, 0.5, 0.75]
BATTERY_BIN_EDGES = [0.3, 0.6]
WHEEL_BIN_EDGES = [0.5, 0.75]
LAND_AHEAD_BIN_EDGES = [0.5]
GROUND_STATION_SOON = 600.0 / ORBIT_PERIOD_SECONDS  # 10분

STATE_SHAPE = (
    len(STORAGE_BIN_EDGES) + 1,
    len(BATTERY_BIN_EDGES) + 1,
    len(WHEEL_BIN_EDGES) + 1,
    2,
    len(LAND_AHEAD_BIN_EDGES) + 1,
    3,
    2,
)


def discretize(observation: np.ndarray) -> tuple:
    """연속 observation → Q-table 인덱스."""
    storage_bin = int(np.digitize(observation[STORAGE_INDEX], STORAGE_BIN_EDGES))
    battery_bin = int(np.digitize(observation[BATTERY_INDEX], BATTERY_BIN_EDGES))
    wheel_bin = int(np.digitize(np.max(np.abs(observation[WHEEL_SPEED_INDICES])), WHEEL_BIN_EDGES))
    over_land_bin = int(observation[OVER_LAND_INDEX] > 0.5)
    land_ahead_bin = int(np.digitize(observation[LAND_AHEAD_INDEX], LAND_AHEAD_BIN_EDGES))
    ground_station_open = observation[GROUND_STATION_OPEN_INDEX]
    if ground_station_open <= 0.0 < observation[GROUND_STATION_CLOSE_INDEX]:
        ground_station_bin = 0  # 교신 중
    elif ground_station_open <= GROUND_STATION_SOON:
        ground_station_bin = 1  # 곧 교신
    else:
        ground_station_bin = 2  # 멀었음
    in_eclipse_bin = int(observation[ECLIPSE_START_INDEX] <= 0.0 < observation[ECLIPSE_END_INDEX])
    return (
        storage_bin,
        battery_bin,
        wheel_bin,
        over_land_bin,
        land_ahead_bin,
        ground_station_bin,
        in_eclipse_bin,
    )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--baud-rate", type=float, default=4e6)
    parser.add_argument("--learning-rate", type=float, default=0.1, help="α")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--epsilon-decay-fraction", type=float, default=0.5, help="전체 스텝 중 ε을 줄이는 비율")
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--checkpoint-every", type=int, default=20_000)
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    arguments.algo = "q_learning"
    random_generator = np.random.default_rng(arguments.seed)
    np.random.seed(arguments.seed)  # BSK-RL 초기 조건 무작위화도 seed에 맞춘다

    run_name = f"q_learning_baud{arguments.baud_rate:.0e}_seed{arguments.seed}".replace("+0", "").replace("+", "")
    if arguments.epsilon_decay_fraction != 0.5:
        run_name += f"_epsdecay{arguments.epsilon_decay_fraction:g}"
    if arguments.learning_rate != 0.1:
        run_name += f"_alpha{arguments.learning_rate:g}"
    run_directory = os.path.abspath(os.path.join(RESULTS_ROOT, run_name))
    checkpoint_directory = os.path.join(run_directory, "checkpoints")
    os.makedirs(checkpoint_directory, exist_ok=True)
    with open(os.path.join(run_directory, "config.json"), "w") as config_file:
        json.dump(vars(arguments), config_file, indent=2)

    q_table = np.zeros(STATE_SHAPE + (len(ACTION_NAMES),))
    visit_counts = np.zeros(STATE_SHAPE, dtype=np.int64)
    env = EpisodeLogger(
        make_env(transmitter_baud_rate=arguments.baud_rate),
        os.path.join(run_directory, "train_episodes.csv"),
    )

    decay_steps = arguments.timesteps * arguments.epsilon_decay_fraction
    start_time = time.time()
    observation, info = env.reset(seed=arguments.seed)
    state = discretize(observation)
    for step_index in range(1, arguments.timesteps + 1):
        epsilon = max(
            arguments.epsilon_end,
            arguments.epsilon_start - (arguments.epsilon_start - arguments.epsilon_end) * step_index / decay_steps,
        )
        if random_generator.random() < epsilon:
            action = int(random_generator.integers(len(ACTION_NAMES)))
        else:
            action = int(np.argmax(q_table[state]))

        observation, reward, terminated, truncated, info = env.step(action)
        next_state = discretize(observation)

        # Q-learning 업데이트: Q(s,a) ← Q(s,a) + α [r + γ max_a' Q(s',a') − Q(s,a)]
        target = reward if terminated else reward + arguments.gamma * np.max(q_table[next_state])
        q_table[state + (action,)] += arguments.learning_rate * (target - q_table[state + (action,)])
        visit_counts[state] += 1

        state = next_state
        if terminated or truncated:
            observation, info = env.reset()
            state = discretize(observation)
        if step_index % arguments.checkpoint_every == 0:
            np.save(os.path.join(checkpoint_directory, f"q_table_{step_index}_steps.npy"), q_table)

    np.save(os.path.join(run_directory, "q_table.npy"), q_table)
    np.save(os.path.join(run_directory, "visit_counts.npy"), visit_counts)
    visited_fraction = np.mean(visit_counts > 0)
    print(
        f"[{run_name}] training done in {(time.time() - start_time) / 60:.1f} min "
        f"(visited {visited_fraction:.0%} of {int(np.prod(STATE_SHAPE))} states)",
        flush=True,
    )

    eval_env = EpisodeLogger(
        make_env(transmitter_baud_rate=arguments.baud_rate),
        os.path.join(run_directory, "eval_episodes.csv"),
    )
    for episode_index in range(arguments.eval_episodes):
        observation, info = eval_env.reset(seed=10_000 + episode_index)
        done = False
        while not done:
            action = int(np.argmax(q_table[discretize(observation)]))
            observation, reward, terminated, truncated, info = eval_env.step(action)
            done = terminated or truncated
    print(f"[{run_name}] evaluation done ({arguments.eval_episodes} episodes)", flush=True)


if __name__ == "__main__":
    main()
