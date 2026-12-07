"""한 궤도(95분)를 애니메이션(GIF)으로 보여 준다: 개선 규칙 vs 학습된 RL.

위: 세계 지도 위 위성 지상 궤적(최종 모델이 고른 행동 색), 지상국, 교신·일식 표시
아래: 두 정책의 현재 행동, 배터리·저장 공간·휠 속도 게이지, 누적 보상 그래프

예시:
    python make_animation.py                                          # 최종 모델, 평가 조건 2번
    python make_animation.py --model ../results_v2/<실행>/model.zip --condition 5 --fps 8

결과: figures/09_animation_condition<N>.gif
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Patch

from figure_style import FIGURE_DIRECTORY
from make_timeline import ACTION_COLORS, RL_COLOR, RULE_COLOR
from policies import improved_rule_policy
from run_model import find_config, make_policy
from sat_env import (
    ACTION_NAMES,
    BATTERY_INDEX,
    ECLIPSE_END_INDEX,
    ECLIPSE_START_INDEX,
    GROUND_STATION_CLOSE_INDEX,
    GROUND_STATION_OPEN_INDEX,
    LAND_MASK,
    STORAGE_INDEX,
    WHEEL_SPEED_INDICES,
    make_env,
    position_to_latitude_longitude,
)

DEFAULT_MODEL = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "results_v2",
    "maskable_ppo_baud4e6_seed1_lr1e-03_gamma0.95_ent0.01_clip0.1_shield70dc_300k", "model.zip",
)
# BSK-RL 기본 지상국 7곳 (bsk_rl/sim/world.py)
GROUND_STATIONS = {
    "Boulder": (40.01, -105.24), "Merritt": (28.32, -80.67), "Singapore": (1.35, 103.82),
    "Weilheim": (47.84, 11.14), "Santiago": (-33.45, -70.67), "Dongara": (-29.25, 114.93), "Hawaii": (19.90, -155.58),
}
ACTION_KOREAN = {"scan": "Scan 관측", "charge": "Charge 충전", "downlink": "Downlink 전송", "desat": "Desat 휠 감속"}
TRACK_SAMPLES_PER_MINUTE = 7  # 1분 궤적을 10초 간격으로 그린다
OCEAN_COLOR, LAND_COLOR = "#dfe9f3", "#c9b99a"


def run_episode(env, policy, environment_seed: int) -> dict:
    """한 궤도를 실행하며 매분 행동·위성 상태·위성 위치(지상 궤적)를 기록한다."""
    observation, info = env.reset(seed=environment_seed)
    satellite = env.unwrapped.satellites[0]
    record = {key: [] for key in ["action", "battery", "storage", "wheel", "ground_station", "eclipse",
                                  "reward", "track_latitude", "track_longitude"]}
    terminated = truncated = False
    while not (terminated or truncated):
        action = int(policy(observation))
        record["action"].append(ACTION_NAMES[action])
        record["battery"].append(observation[BATTERY_INDEX] * 100)
        record["storage"].append(observation[STORAGE_INDEX] * 100)
        record["wheel"].append(np.max(np.abs(observation[WHEEL_SPEED_INDICES])) * 100)
        record["ground_station"].append(observation[GROUND_STATION_OPEN_INDEX] <= 0.0 < observation[GROUND_STATION_CLOSE_INDEX])
        record["eclipse"].append(observation[ECLIPSE_START_INDEX] <= 0.0 < observation[ECLIPSE_END_INDEX])
        step_start_time = satellite.simulator.sim_time
        track_times = step_start_time + np.linspace(0.0, 60.0, TRACK_SAMPLES_PER_MINUTE)
        latitude, longitude = position_to_latitude_longitude(satellite.trajectory.r_BP_P(track_times))
        record["track_latitude"].append(latitude)
        record["track_longitude"].append(longitude)
        observation, reward, terminated, truncated, info = env.step(action)
        record["reward"].append(reward)
    record["failed"] = terminated
    record["cumulative_reward"] = np.cumsum(record["reward"])
    return record


def split_at_date_line(latitude: np.ndarray, longitude: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """경도 ±180° 를 넘어가는 곳에서 선을 끊어 지도 반대편까지 가로지르는 선이 생기지 않게 한다."""
    breaks = np.where(np.abs(np.diff(longitude)) > 180)[0] + 1
    return list(zip(np.split(latitude, breaks), np.split(longitude, breaks)))


def draw_gauge(axis, row: float, label: str) -> tuple:
    axis.barh(row, 100, height=0.55, color="#eeeeee", zorder=1)
    bar = axis.barh(row, 0, height=0.55, color="#888888", zorder=2)[0]
    axis.text(-3, row, label, ha="right", va="center", fontsize=9)
    value_text = axis.text(102, row, "", ha="left", va="center", fontsize=9)
    return bar, value_text


def gauge_color(kind: str, value: float) -> str:
    if kind == "battery":
        return "#e24d4d" if value < 15 else ("#f2a600" if value < 30 else "#2e9e5b")
    if kind == "wheel":
        return "#e24d4d" if value > 85 else ("#f2a600" if value > 70 else "#2e86ab")
    return "#6c7a89"


def build_policy_panel(figure, grid_cell, title: str, title_color: str) -> dict:
    axis = figure.add_subplot(grid_cell)
    axis.set_xlim(-38, 125)
    axis.set_ylim(-0.6, 3.9)
    axis.axis("off")
    axis.text(-38, 3.55, title, fontsize=12, fontweight="bold", color=title_color, va="center")
    action_text = axis.text(-38, 2.75, "", fontsize=11, fontweight="bold", va="center",
                            bbox=dict(boxstyle="round,pad=0.35", facecolor="#ffffff", edgecolor="none"))
    panel = {"axis": axis, "action_text": action_text}
    for row, (kind, label) in zip([1.8, 0.9, 0.0], [("battery", "배터리"), ("storage", "저장 공간"), ("wheel", "휠 속도")]):
        panel[kind] = draw_gauge(axis, row, label)
    axis.axvline(100, ymin=0.02, ymax=0.18, color="#e24d4d", linewidth=1.2, linestyle=":")
    return panel


def update_policy_panel(panel: dict, record: dict, minute: int) -> None:
    index = min(minute, len(record["action"]) - 1)
    if record["failed"] and minute >= len(record["action"]):
        panel["action_text"].set_text(" 실패 (위성 고장) ")
        panel["action_text"].get_bbox_patch().set_facecolor("#e24d4d")
        panel["action_text"].set_color("white")
    else:
        action_name = record["action"][index]
        panel["action_text"].set_text(f" {ACTION_KOREAN[action_name]} ")
        panel["action_text"].get_bbox_patch().set_facecolor(ACTION_COLORS[action_name])
        panel["action_text"].set_color("white")
    for kind in ["battery", "storage", "wheel"]:
        bar, value_text = panel[kind]
        value = record[kind][index]
        bar.set_width(value)
        bar.set_color(gauge_color(kind, value))
        value_text.set_text(f"{value:.0f}%")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--condition", type=int, default=2, help="평가 조건 번호 0~19 (seed 10000 + 번호)")
    parser.add_argument("--label", default="최종 모델 (RL)")
    parser.add_argument("--fps", type=int, default=6)
    parser.add_argument("--dpi", type=int, default=100)
    arguments = parser.parse_args()

    config = find_config(arguments.model)
    rl_policy = make_policy(arguments.model, config["algo"], config.get("shield", False),
                            config.get("shield_wheel_threshold", 0.8), config.get("shield_allow_charge", False))
    env = make_env(transmitter_baud_rate=config["baud_rate"])
    environment_seed = 10_000 + arguments.condition
    rule_record = run_episode(env, improved_rule_policy, environment_seed)
    rl_record = run_episode(env, rl_policy, environment_seed)
    print(f"condition {arguments.condition}: rule {rule_record['cumulative_reward'][-1]:.1f}, "
          f"RL {rl_record['cumulative_reward'][-1]:.1f}")
    total_minutes = max(len(rule_record["action"]), len(rl_record["action"]))

    figure = plt.figure(figsize=(12, 6.75))
    grid = figure.add_gridspec(2, 3, height_ratios=[1.55, 1], width_ratios=[1, 1, 1.15],
                               left=0.04, right=0.98, top=0.93, bottom=0.07, hspace=0.18, wspace=0.12)
    figure.suptitle(f"한 궤도(95분) 동안의 위성 운용: 개선 규칙 vs {arguments.label}  (평가 조건 {arguments.condition}번)",
                    fontsize=13, fontweight="bold", x=0.04, ha="left")

    # ---------- 세계 지도와 지상 궤적 (궤도는 두 정책이 같다)
    map_axis = figure.add_subplot(grid[0, :])
    land_image = np.where(LAND_MASK[::-4, ::4], 1.0, 0.0)
    map_axis.imshow(land_image, extent=[-180, 180, -90, 90], cmap=plt.matplotlib.colors.ListedColormap([OCEAN_COLOR, LAND_COLOR]),
                    interpolation="nearest", aspect="auto", zorder=0)
    map_axis.set_xlim(-180, 180)
    map_axis.set_ylim(-90, 90)
    map_axis.set_xticks([])
    map_axis.set_yticks([])
    for spine in map_axis.spines.values():
        spine.set_visible(False)
    full_latitude = np.concatenate(rl_record["track_latitude"])
    full_longitude = np.concatenate(rl_record["track_longitude"])
    for latitude, longitude in split_at_date_line(full_latitude, full_longitude):
        map_axis.plot(longitude, latitude, color="#8a9bb0", linewidth=1, linestyle=":", zorder=1)
    station_markers = {}
    for name, (latitude, longitude) in GROUND_STATIONS.items():
        station_markers[name] = map_axis.scatter(longitude, latitude, marker="^", s=70, color="#5b6b7d",
                                                 edgecolor="white", linewidth=0.8, zorder=4)
        map_axis.text(longitude + 3, latitude - 6, name, fontsize=7, color="#5b6b7d", zorder=4)
    satellite_marker = map_axis.scatter([], [], s=150, marker="o", color="white", edgecolor="#111111", linewidth=2, zorder=6)
    link_line, = map_axis.plot([], [], color="#257de0", linewidth=2, linestyle="--", zorder=5)
    status_text = map_axis.text(-176, 82, "", fontsize=11, fontweight="bold", va="top", color="#111111", zorder=7,
                                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85, edgecolor="none"))
    legend_handles = [Patch(color=color, label=ACTION_KOREAN[name]) for name, color in ACTION_COLORS.items()]
    map_axis.legend(handles=legend_handles, loc="lower left", ncol=4, fontsize=8, framealpha=0.9,
                    title=f"궤적 색 = {arguments.label}의 행동", title_fontsize=8)

    # ---------- 정책별 패널과 누적 보상
    rule_panel = build_policy_panel(figure, grid[1, 0], "개선 규칙", RULE_COLOR)
    rl_panel = build_policy_panel(figure, grid[1, 1], arguments.label, RL_COLOR)
    reward_axis = figure.add_subplot(grid[1, 2])
    reward_axis.set_xlim(0, 108)
    reward_axis.set_ylim(0, max(rule_record["cumulative_reward"][-1], rl_record["cumulative_reward"][-1]) * 1.15 + 1)
    reward_axis.set_title("누적 보상 (내려보낸 육지 데이터, 10 Mbit = 1)", fontsize=9, loc="left")
    reward_axis.set_xlabel("시간 (분)", fontsize=8)
    reward_axis.tick_params(labelsize=8)
    rule_line, = reward_axis.step([], [], where="post", color=RULE_COLOR, linestyle="--", linewidth=1.8, label="개선 규칙")
    rl_line, = reward_axis.step([], [], where="post", color=RL_COLOR, linewidth=2.2, label=arguments.label)
    rule_value_text = reward_axis.text(0, 0, "", fontsize=9, color=RULE_COLOR, fontweight="bold")
    rl_value_text = reward_axis.text(0, 0, "", fontsize=9, color=RL_COLOR, fontweight="bold")
    reward_axis.legend(loc="upper left", fontsize=8)
    ground_station_spans = []

    hold_frames = arguments.fps * 3  # 마지막 장면을 3초 동안 보여 준다

    def draw_frame(frame_index: int):
        minute = min(frame_index, total_minutes - 1)
        # 지상 궤적: 지금까지 지나온 구간을 행동 색으로 칠한다
        if frame_index < total_minutes and minute < len(rl_record["action"]):
            latitude, longitude = rl_record["track_latitude"][minute], rl_record["track_longitude"][minute]
            for segment_latitude, segment_longitude in split_at_date_line(latitude, longitude):
                map_axis.plot(segment_longitude, segment_latitude, color=ACTION_COLORS[rl_record["action"][minute]],
                              linewidth=4, solid_capstyle="round", zorder=3)
            satellite_marker.set_offsets([[longitude[-1], latitude[-1]]])
            in_view = rl_record["ground_station"][minute]
            nearest_station = min(GROUND_STATIONS, key=lambda name: np.hypot(GROUND_STATIONS[name][0] - latitude[-1],
                                                                              GROUND_STATIONS[name][1] - longitude[-1]))
            for name, marker in station_markers.items():
                marker.set_color("#257de0" if in_view and name == nearest_station else "#5b6b7d")
                marker.set_sizes([150 if in_view and name == nearest_station else 70])
            if in_view:
                station_latitude, station_longitude = GROUND_STATIONS[nearest_station]
                link_line.set_data([longitude[-1], station_longitude], [latitude[-1], station_latitude])
            else:
                link_line.set_data([], [])
            badges = ["지상국 교신 가능" if in_view else "", "일식 (충전 불가)" if rl_record["eclipse"][minute] else ""]
            status_text.set_text(f"{minute + 1:2d}분   " + "   ".join(badge for badge in badges if badge))
            if in_view and minute not in ground_station_spans:
                reward_axis.axvspan(minute, minute + 1, color="#cfe3fb", linewidth=0, zorder=0)
                ground_station_spans.append(minute)

        update_policy_panel(rule_panel, rule_record, minute if frame_index < total_minutes else len(rule_record["action"]))
        update_policy_panel(rl_panel, rl_record, minute if frame_index < total_minutes else len(rl_record["action"]))
        for line, value_text, record in [(rule_line, rule_value_text, rule_record), (rl_line, rl_value_text, rl_record)]:
            shown = min(minute + 1, len(record["cumulative_reward"]))
            times = np.arange(1, shown + 1)
            values = record["cumulative_reward"][:shown]
            line.set_data(np.concatenate([[0], times]), np.concatenate([[0], values]))
            value_text.set_position((times[-1] + 1, values[-1]))
            value_text.set_text(f"{values[-1]:.1f}")
        return []

    animation = FuncAnimation(figure, draw_frame, frames=total_minutes + hold_frames, interval=1000 / arguments.fps)
    output_path = os.path.join(FIGURE_DIRECTORY, f"09_animation_condition{arguments.condition}.gif")
    animation.save(output_path, writer=PillowWriter(fps=arguments.fps), dpi=arguments.dpi)
    print(f"saved {os.path.abspath(output_path)} ({os.path.getsize(output_path) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
