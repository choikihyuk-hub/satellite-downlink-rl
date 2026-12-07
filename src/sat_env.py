"""BSK-RL 기반 위성 다운링크 스케줄링 환경 (v2).

위성 1대가 매 스텝(60초)마다 Scan(관측) / Charge(충전) / Downlink(전송) / Desat(반작용휠 감속)
중 하나를 고른다.

보상: 지상국으로 내려보낸 **육지 데이터** 양에 비례한다. 바다 위에서 관측한 데이터는 가치가 0이지만
저장 공간과 전력은 똑같이 차지한다. 저장 공간 안의 데이터는 육지/바다 비율로 추적하고,
다운링크할 때 그 비율만큼 육지 데이터가 내려간 것으로 본다.

실패: 배터리가 바닥나거나 반작용휠 속도가 한계를 넘으면 failure_penalty를 받고 에피소드가 끝난다.

전력·자세 파라미터는 BSK-RL 공식 예제(examples/rllib_training.ipynb)를 바탕으로 하고,
데이터 파라미터(저장 용량, 관측·전송 속도)는 다운링크가 병목이 되도록 직접 정했다.
"""

import os
from typing import Optional

import gymnasium as gym
import numpy as np

from bsk_rl import act, data, obs, sats, scene
from bsk_rl.sim import dyn, fsw

ORBIT_PERIOD_SECONDS = 5700.0
STEP_SECONDS = 60.0
LAND_LOOKAHEAD_STEPS = 10  # 앞으로 10분 동안의 육지 비율을 관측에 넣는다
INITIAL_STORAGE_LAND_FRACTION = 0.5  # 에피소드 시작 시 이미 저장된 데이터 중 육지 데이터 비율 (가정)

ACTION_NAMES = ["scan", "charge", "downlink", "desat"]
SCAN_ACTION, CHARGE_ACTION, DOWNLINK_ACTION, DESAT_ACTION = 0, 1, 2, 3

# observation 벡터에서 각 값의 위치 (DownlinkSatellite.observation_spec 순서)
STORAGE_INDEX = 0
BATTERY_INDEX = 1
WHEEL_SPEED_INDICES = [2, 3, 4]  # 반작용휠 3개의 속도 / 최대 속도 (−1~1)
OVER_LAND_INDEX = 5  # 지금 위성 바로 아래가 육지면 1
LAND_AHEAD_INDEX = 6  # 앞으로 10분 동안 지나갈 지점 중 육지 비율 (0~1)
ECLIPSE_START_INDEX, ECLIPSE_END_INDEX = 7, 8
GROUND_STATION_OPEN_INDEX, GROUND_STATION_CLOSE_INDEX = 9, 10


# ---------------------------------------------------------------------------
# 육지/바다 판별
# ---------------------------------------------------------------------------
# 0.1° 격자 육지 지도 [위도 칸 1800, 경도 칸 3600]. make_land_mask.py로 만든다.
# (global-land-mask의 1km 지도를 그대로 쓰면 프로세스마다 메모리를 약 1GB 써서 줄였다)
LAND_MASK_GRID_DEGREES = 0.1
LAND_MASK = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "land_mask_0p1deg.npy"))


def is_land(latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    latitude_index = np.clip(((np.asarray(latitude) + 90) / LAND_MASK_GRID_DEGREES).astype(int), 0, LAND_MASK.shape[0] - 1)
    longitude_index = np.clip(((np.asarray(longitude) + 180) / LAND_MASK_GRID_DEGREES).astype(int), 0, LAND_MASK.shape[1] - 1)
    return LAND_MASK[latitude_index, longitude_index]


def position_to_latitude_longitude(position_planet_fixed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """지구 고정 좌표계 위치 [m] → 위성 바로 아래 지점의 위도·경도 [deg] (구형 지구 근사)."""
    position = np.atleast_2d(position_planet_fixed)
    x, y, z = position[:, 0], position[:, 1], position[:, 2]
    latitude = np.degrees(np.arctan2(z, np.hypot(x, y)))
    longitude = np.degrees(np.arctan2(y, x))
    return latitude, longitude


def is_over_land(satellite) -> float:
    latitude, longitude = position_to_latitude_longitude(satellite.dynamics.r_BN_P)
    return float(is_land(latitude, longitude)[0])


def land_fraction_ahead(satellite) -> float:
    current_time = satellite.simulator.sim_time
    future_times = current_time + STEP_SECONDS * np.arange(1, LAND_LOOKAHEAD_STEPS + 1)
    satellite.trajectory.extend_to(future_times[-1] + STEP_SECONDS)
    future_positions = satellite.trajectory.r_BP_P(future_times)
    latitude, longitude = position_to_latitude_longitude(future_positions)
    return float(np.mean(is_land(latitude, longitude)))


# ---------------------------------------------------------------------------
# 보상: 지상국으로 내려보낸 육지 데이터 양
# ---------------------------------------------------------------------------
class DownlinkedData(data.base.Data):
    """한 스텝 동안 내려보낸 육지 데이터 양 [bit]."""

    def __init__(self, downlinked_bits: float = 0.0) -> None:
        self.downlinked_bits = downlinked_bits

    def __add__(self, other: "DownlinkedData") -> "DownlinkedData":
        return self.__class__(self.downlinked_bits + other.downlinked_bits)


class LandDataStore(data.base.DataStore):
    """저장 공간 안의 육지 데이터 양을 추적한다.

    - 저장량이 늘면(Scan) 스텝 시작 시점에 육지 위였을 때만 육지 데이터로 센다.
    - 저장량이 줄면(Downlink) 줄어든 양 × (육지 데이터 / 전체 데이터) 만큼 육지 데이터가 내려간 것으로 본다.
    Scan과 Downlink는 동시에 일어나지 않으므로 저장량 변화로 둘을 구분할 수 있다.
    """

    data_type = DownlinkedData

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.land_bits_in_storage: Optional[float] = None

    def get_log_state(self) -> tuple[float, float]:
        storage_message = self.satellite.dynamics.storageUnit.storageUnitDataOutMsg.read()
        return storage_message.storageLevel, is_over_land(self.satellite)

    def compare_log_states(self, old_state: tuple[float, float], new_state: tuple[float, float]) -> DownlinkedData:
        old_storage_bits, old_over_land = old_state
        new_storage_bits, _ = new_state
        if self.land_bits_in_storage is None:
            self.land_bits_in_storage = old_storage_bits * INITIAL_STORAGE_LAND_FRACTION

        storage_change = new_storage_bits - old_storage_bits
        downlinked_land_bits = 0.0
        if storage_change > 0 and old_over_land:
            self.land_bits_in_storage += storage_change
        elif storage_change < 0 and old_storage_bits > 0:
            land_fraction = min(self.land_bits_in_storage / old_storage_bits, 1.0)
            downlinked_land_bits = -storage_change * land_fraction
            self.land_bits_in_storage -= downlinked_land_bits
        self.land_bits_in_storage = min(max(self.land_bits_in_storage, 0.0), new_storage_bits)
        return DownlinkedData(downlinked_bits=downlinked_land_bits)


class DownlinkedLandDataReward(data.base.GlobalReward):
    """내려보낸 육지 데이터 양에 비례하는 보상 (보상 1 = 10 Mbit)."""

    data_store_type = LandDataStore

    def __init__(self, reward_per_bit: float = 1e-7) -> None:
        super().__init__()
        self.reward_per_bit = reward_per_bit

    def calculate_reward(self, new_data_dict: dict[str, DownlinkedData]) -> dict[str, float]:
        return {
            satellite_name: downlinked_data.downlinked_bits * self.reward_per_bit
            for satellite_name, downlinked_data in new_data_dict.items()
        }


# ---------------------------------------------------------------------------
# 위성 정의
# ---------------------------------------------------------------------------
class ScanningDownlinkDynModel(dyn.ContinuousImagingDynModel, dyn.GroundStationDynModel):
    """연속 관측(nadir scanning) + 지상국 다운링크가 모두 가능한 동역학 모델."""


class DownlinkSatellite(sats.AccessSatellite):
    observation_spec = [
        obs.SatProperties(
            dict(prop="storage_level_fraction"),
            dict(prop="battery_charge_fraction"),
            dict(prop="wheel_speeds_fraction"),
            dict(prop="over_land", fn=is_over_land),
            dict(prop="land_fraction_ahead", fn=land_fraction_ahead),
        ),
        obs.Eclipse(norm=ORBIT_PERIOD_SECONDS),
        obs.OpportunityProperties(
            dict(prop="opportunity_open", norm=ORBIT_PERIOD_SECONDS),
            dict(prop="opportunity_close", norm=ORBIT_PERIOD_SECONDS),
            type="ground_station",
            n_ahead_observe=1,
        ),
    ]
    action_spec = [
        act.Scan(duration=STEP_SECONDS),
        act.Charge(duration=STEP_SECONDS),
        act.Downlink(duration=STEP_SECONDS),
        act.Desat(duration=STEP_SECONDS),
    ]
    dyn_type = ScanningDownlinkDynModel
    fsw_type = fsw.ContinuousImagingFSWModel


def make_satellite_args(
    transmitter_baud_rate: float = 4e6,
    instrument_baud_rate: float = 2e6,
    data_storage_capacity: float = 2e9,
    disturbance_torque_scale: float = 0.0005,
    initial_wheel_speed_rpm: float = 5500.0,
) -> dict:
    """위성 파라미터. 대역폭 실험은 transmitter_baud_rate를 바꿔서 한다."""
    battery_capacity_joules = 200.0 * 3600  # 200 Wh
    satellite_args = DownlinkSatellite.default_sat_args()
    # 데이터 (직접 정한 값: 다운링크가 병목이 되도록)
    satellite_args["transmitterBaudRate"] = -transmitter_baud_rate  # BSK는 전송(소비)을 음수로 표현
    satellite_args["instrumentBaudRate"] = instrument_baud_rate
    satellite_args["dataStorageCapacity"] = data_storage_capacity
    satellite_args["storageInit"] = lambda: np.random.uniform(0.0, 0.5) * data_storage_capacity
    # 전력 (BSK-RL 공식 예제 값)
    satellite_args["batteryStorageCapacity"] = battery_capacity_joules
    satellite_args["storedCharge_Init"] = lambda: np.random.uniform(0.3, 1.0) * battery_capacity_joules
    satellite_args["basePowerDraw"] = -10.0  # W, 항상 소비
    satellite_args["instrumentPowerDraw"] = -30.0  # W, Scan 중
    satellite_args["transmitterPowerDraw"] = -25.0  # W, Downlink 중
    satellite_args["thrusterPowerDraw"] = -80.0  # W, Desat 중
    satellite_args["panelArea"] = 0.25  # m^2
    # 자세·반작용휠 (BSK-RL 공식 예제 기반)
    # 예제 값(외란 0.0001 N*m, 초기 휠 속도 ±3000 RPM)으로는 1궤도 안에 휠이 포화되지 않아 Desat이
    # 필요 없었다. "휠 운동량이 쌓인 상태에서 운용을 시작한다"는 가정으로 외란 0.0005 N*m,
    # 초기 휠 속도 ±5500 RPM(최대 6000)을 기본값으로 쓴다. 이 값에서 Desat 없이 운용하면
    # 6 에피소드 중 2번 휠 포화로 실패했다 (12/2 테스트).
    satellite_args["imageAttErrorRequirement"] = 0.1
    satellite_args["imageRateErrorRequirement"] = 0.1
    satellite_args["disturbance_vector"] = lambda: np.random.normal(scale=disturbance_torque_scale, size=3)  # N*m
    satellite_args["maxWheelSpeed"] = 6000.0  # RPM, 넘으면 실패
    satellite_args["wheelSpeeds"] = lambda: np.random.uniform(
        -initial_wheel_speed_rpm, initial_wheel_speed_rpm, 3
    )  # RPM
    satellite_args["desatAttitude"] = "nadir"
    return satellite_args


def make_env(
    transmitter_baud_rate: float = 4e6,
    time_limit: float = ORBIT_PERIOD_SECONDS,
    failure_penalty: float = -10.0,
    log_level: str = "ERROR",
    satellite_args: Optional[dict] = None,
) -> gym.Env:
    if satellite_args is None:
        satellite_args = make_satellite_args(transmitter_baud_rate=transmitter_baud_rate)
    satellite = DownlinkSatellite("EO1", sat_args=satellite_args)
    return gym.make(
        "SatelliteTasking-v1",
        satellite=satellite,
        scenario=scene.UniformNadirScanning(),
        rewarder=DownlinkedLandDataReward(),
        time_limit=time_limit,
        failure_penalty=failure_penalty,
        log_level=log_level,
    )


# ---------------------------------------------------------------------------
# Action mask (MaskablePPO용)
# ---------------------------------------------------------------------------
SHIELD_WHEEL_THRESHOLD = 0.8  # 휠 속도가 최대의 80%를 넘으면 Desat만 허용
SHIELD_BATTERY_THRESHOLD = 0.15  # 배터리가 15% 미만이면 Charge만 허용


def compute_action_mask(
    observation: np.ndarray,
    use_shield: bool = False,
    shield_wheel_threshold: float = SHIELD_WHEEL_THRESHOLD,
    shield_allow_charge: bool = False,
) -> np.ndarray:
    """지금 고를 수 있는 행동 = True.

    기본 마스크 (운용 제약):
    - Scan: 위성 바로 아래가 육지일 때만 (바다 데이터는 가치가 없음)
    - Downlink: 지상국 교신 중일 때만
    - Charge, Desat: 항상 가능

    안전 실드 (use_shield=True, BSK-RL "Shielded training" 예제와 같은 발상):
    - 반작용휠 속도 > shield_wheel_threshold (기본 80%) → Desat만
      (shield_allow_charge=True면 Desat 또는 Charge. 초기 휠 상태에 따라 Desat 자세로 도는 것 자체가
       휠을 포화시키는 경우가 있어서, Charge와 번갈아 쓸 수 있게 한다 — 평가 조건 11번 분석)
    - 배터리 < 15% → Charge만
    """
    if use_shield:
        if np.max(np.abs(observation[WHEEL_SPEED_INDICES])) > shield_wheel_threshold:
            return np.array([False, shield_allow_charge, False, True], dtype=bool)
        if observation[BATTERY_INDEX] < SHIELD_BATTERY_THRESHOLD:
            return np.array([False, True, False, False], dtype=bool)
    ground_station_in_view = (
        observation[GROUND_STATION_OPEN_INDEX] <= 0.0 < observation[GROUND_STATION_CLOSE_INDEX]
    )
    return np.array(
        [observation[OVER_LAND_INDEX] > 0.5, True, ground_station_in_view, True],
        dtype=bool,
    )


class ActionMaskWrapper(gym.Wrapper):
    """마지막 observation을 기억해 두고 sb3-contrib MaskablePPO가 부르는 action_masks()를 제공한다."""

    def __init__(
        self,
        env: gym.Env,
        use_shield: bool = False,
        shield_wheel_threshold: float = SHIELD_WHEEL_THRESHOLD,
        shield_allow_charge: bool = False,
    ) -> None:
        super().__init__(env)
        self.use_shield = use_shield
        self.shield_wheel_threshold = shield_wheel_threshold
        self.shield_allow_charge = shield_allow_charge
        self.last_observation: Optional[np.ndarray] = None

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.last_observation = observation
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.last_observation = observation
        return observation, reward, terminated, truncated, info

    def action_masks(self) -> np.ndarray:
        return compute_action_mask(
            self.last_observation, self.use_shield, self.shield_wheel_threshold, self.shield_allow_charge
        )
