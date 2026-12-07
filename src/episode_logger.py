"""에피소드마다 보상·길이·성공 여부·실패 원인·다운링크량을 CSV에 한 줄씩 기록하는 Gymnasium wrapper."""

import csv
import os
import time

import gymnasium as gym
import numpy as np

from sat_env import ACTION_NAMES, BATTERY_INDEX, STORAGE_INDEX, WHEEL_SPEED_INDICES

BITS_PER_REWARD = 1e7  # DownlinkedDataReward.reward_per_bit = 1e-7 의 역수

CSV_COLUMNS = [
    "episode",
    "total_steps",
    "reward",
    "length",
    "success",
    "failure_cause",
    "downlinked_gbit",
    "final_storage",
    "final_battery",
    "final_max_wheel_speed",
    *[f"{action_name}_count" for action_name in ACTION_NAMES],
    "wall_time",
]

# failure_cause 코드: 0 = 실패 없음, 1 = 배터리 방전, 2 = 반작용휠 포화, 3 = 기타
FAILURE_NONE, FAILURE_BATTERY, FAILURE_WHEEL, FAILURE_OTHER = 0, 1, 2, 3


class EpisodeLogger(gym.Wrapper):
    """에피소드가 끝날 때마다 통계를 CSV로 저장한다.

    success: 실패(terminated) 없이 time limit까지 운용했으면 1.
    downlinked_gbit: 실패 페널티를 뺀 양(+)의 보상만 합쳐서 bit로 환산.
    """

    def __init__(self, env: gym.Env, csv_path: str) -> None:
        super().__init__(env)
        self.csv_path = csv_path
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        with open(csv_path, "w", newline="") as csv_file:
            csv.writer(csv_file).writerow(CSV_COLUMNS)
        self.episode_index = 0
        self.total_steps = 0
        self.start_time = time.time()
        self._reset_episode_stats()

    def _reset_episode_stats(self) -> None:
        self.episode_reward = 0.0
        self.episode_length = 0
        self.downlink_reward = 0.0
        self.action_counts = np.zeros(len(ACTION_NAMES), dtype=int)

    def reset(self, **kwargs):
        self._reset_episode_stats()
        return self.env.reset(**kwargs)

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.episode_reward += reward
        self.episode_length += 1
        self.total_steps += 1
        self.downlink_reward += max(reward, 0.0)
        self.action_counts[int(action)] += 1
        if terminated or truncated:
            self._write_row(observation, failure_cause=self._failure_cause() if terminated else FAILURE_NONE)
        return observation, reward, terminated, truncated, info

    def _failure_cause(self) -> int:
        try:
            dynamics = self.env.unwrapped.satellite.dynamics
            if not dynamics.battery_valid():
                return FAILURE_BATTERY
            if not dynamics.rw_speeds_valid():
                return FAILURE_WHEEL
        except AttributeError:
            pass
        return FAILURE_OTHER

    def _write_row(self, final_observation, failure_cause: int) -> None:
        self.episode_index += 1
        row = [
            self.episode_index,
            self.total_steps,
            round(self.episode_reward, 4),
            self.episode_length,
            int(failure_cause == FAILURE_NONE),
            failure_cause,
            round(self.downlink_reward * BITS_PER_REWARD / 1e9, 4),
            round(float(final_observation[STORAGE_INDEX]), 4),
            round(float(final_observation[BATTERY_INDEX]), 4),
            round(float(np.max(np.abs(final_observation[WHEEL_SPEED_INDICES]))), 4),
            *self.action_counts.tolist(),
            round(time.time() - self.start_time, 1),
        ]
        with open(self.csv_path, "a", newline="") as csv_file:
            csv.writer(csv_file).writerow(row)
