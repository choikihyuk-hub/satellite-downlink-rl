"""학습 없는 비교 기준(baseline) 정책들.

observation 순서는 sat_env.py의 *_INDEX 상수를 따른다.
"""

import numpy as np

from sat_env import (
    BATTERY_INDEX,
    CHARGE_ACTION,
    DESAT_ACTION,
    DOWNLINK_ACTION,
    GROUND_STATION_CLOSE_INDEX,
    GROUND_STATION_OPEN_INDEX,
    OVER_LAND_INDEX,
    SCAN_ACTION,
    STORAGE_INDEX,
    WHEEL_SPEED_INDICES,
)

LOW_BATTERY_THRESHOLD = 0.3
HIGH_WHEEL_SPEED_THRESHOLD = 0.7
FULL_STORAGE_THRESHOLD = 0.95


def ground_station_in_view(observation: np.ndarray) -> bool:
    return observation[GROUND_STATION_OPEN_INDEX] <= 0.0 < observation[GROUND_STATION_CLOSE_INDEX]


def max_wheel_speed_fraction(observation: np.ndarray) -> float:
    return float(np.max(np.abs(observation[WHEEL_SPEED_INDICES])))


def simple_rule_policy(observation: np.ndarray) -> int:
    """우선순위 규칙 (육지/바다는 구분하지 않음).

    1. 배터리 30% 미만 → Charge
    2. 반작용휠 속도가 최대의 70% 초과 → Desat
    3. 지상국이 보이고 보낼 데이터가 있음 → Downlink
    4. 그 외 → Scan
    """
    if observation[BATTERY_INDEX] < LOW_BATTERY_THRESHOLD:
        return CHARGE_ACTION
    if max_wheel_speed_fraction(observation) > HIGH_WHEEL_SPEED_THRESHOLD:
        return DESAT_ACTION
    if ground_station_in_view(observation) and observation[STORAGE_INDEX] > 0.01:
        return DOWNLINK_ACTION
    return SCAN_ACTION


def improved_rule_policy(observation: np.ndarray) -> int:
    """simple_rule + Scan 대신 Charge를 고르는 두 가지 경우.

    - 바다 위 (관측해도 가치 없음)
    - 저장 공간이 95% 이상 참 (더 쌓을 수 없음)
    """
    action = simple_rule_policy(observation)
    if action == SCAN_ACTION and (
        observation[OVER_LAND_INDEX] < 0.5 or observation[STORAGE_INDEX] >= FULL_STORAGE_THRESHOLD
    ):
        return CHARGE_ACTION
    return action


BASELINE_POLICIES = {
    "simple_rule": simple_rule_policy,
    "improved_rule": improved_rule_policy,
}
