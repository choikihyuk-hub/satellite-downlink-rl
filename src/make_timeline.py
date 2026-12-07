"""한 궤도(95분) 동안 규칙 기반과 학습된 RL이 고른 행동과 위성 상태를 나란히 그린다.

예시:
    python make_timeline.py                                   # 기본 모델, 조건 자동 선택
    python make_timeline.py --model ../results_v2/<실행>/model.zip --condition 3

조건 자동 선택: 평가 조건 20개(seed 10000~10019) 중 개선 규칙이 성공하면서 지상국 교신이 가장 긴 조건.
결과: figures/08_timeline_condition<N>.png
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from figure_style import TEXT_SECONDARY, save_figure
from policies import improved_rule_policy
from run_model import find_config, make_policy
from sat_env import (
    ACTION_NAMES,
    BATTERY_INDEX,
    ECLIPSE_END_INDEX,
    ECLIPSE_START_INDEX,
    GROUND_STATION_CLOSE_INDEX,
    GROUND_STATION_OPEN_INDEX,
    OVER_LAND_INDEX,
    STORAGE_INDEX,
    WHEEL_SPEED_INDICES,
    make_env,
)

DEFAULT_MODEL = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "results_v2", "maskable_ppo_baud4e6_seed0_shield70", "model.zip"
)
ACTION_COLORS = {"scan": "#00b894", "charge": "#f2a600", "downlink": "#257de0", "desat": "#e24d8b"}
ACTION_LABELS = {"scan": "Scan (관측)", "charge": "Charge (충전)", "downlink": "Downlink (전송)", "desat": "Desat (휠 감속)"}
RULE_COLOR = "#191919"
RL_COLOR = "#d99500"


def run_episode(env, policy, environment_seed: int) -> dict:
    observation, info = env.reset(seed=environment_seed)
    record = {key: [] for key in ["action", "battery", "storage", "wheel", "ground_station", "eclipse", "land", "reward"]}
    terminated = truncated = False
    while not (terminated or truncated):
        action = int(policy(observation))
        record["action"].append(ACTION_NAMES[action])
        record["battery"].append(observation[BATTERY_INDEX] * 100)
        record["storage"].append(observation[STORAGE_INDEX] * 100)
        record["wheel"].append(np.max(np.abs(observation[WHEEL_SPEED_INDICES])) * 100)
        record["ground_station"].append(
            observation[GROUND_STATION_OPEN_INDEX] <= 0.0 < observation[GROUND_STATION_CLOSE_INDEX]
        )
        record["eclipse"].append(observation[ECLIPSE_START_INDEX] <= 0.0 < observation[ECLIPSE_END_INDEX])
        record["land"].append(observation[OVER_LAND_INDEX] > 0.5)
        observation, reward, terminated, truncated, info = env.step(action)
        record["reward"].append(reward)
    record["failed"] = terminated
    record["total_reward"] = float(np.sum(record["reward"]))
    return record


def choose_condition(env) -> int:
    best_condition, best_score = 0, -1.0
    for condition_index in range(20):
        record = run_episode(env, improved_rule_policy, 10_000 + condition_index)
        score = np.sum(record["ground_station"]) if not record["failed"] else -1
        print(f"condition {condition_index:2d}: rule reward {record['total_reward']:6.1f}, "
              f"ground station minutes {np.sum(record['ground_station'])}, failed {record['failed']}")
        if score > best_score:
            best_condition, best_score = condition_index, score
    return best_condition


def shade_context(axis, record: dict):
    """지상국 교신 가능 시간(연한 파랑)과 일식(회색)을 배경에 칠한다."""
    for minute, (in_view, in_eclipse) in enumerate(zip(record["ground_station"], record["eclipse"])):
        if in_eclipse:
            axis.axvspan(minute, minute + 1, color="#d9d9d9", alpha=0.6, linewidth=0, zorder=0)
        if in_view:
            axis.axvspan(minute, minute + 1, color="#cfe3fb", alpha=0.9, linewidth=0, zorder=0)


def draw_action_strip(axis, record: dict, row: float, label: str):
    for minute, action_name in enumerate(record["action"]):
        axis.add_patch(plt.Rectangle((minute, row - 0.35), 1, 0.7, color=ACTION_COLORS[action_name], linewidth=0))
    if record["failed"]:
        axis.annotate("실패", (len(record["action"]), row), xytext=(4, 0), textcoords="offset points", va="center",
                      fontsize=8, color="#ec4647", fontweight="bold")
    axis.text(-1.5, row, label, ha="right", va="center", fontsize=9)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--condition", type=int, default=None, help="평가 조건 번호 0~19 (seed 10000 + 번호)")
    parser.add_argument("--label", default=None, help="그림에 쓸 RL 정책 이름")
    arguments = parser.parse_args()

    config = find_config(arguments.model)
    rl_policy = make_policy(arguments.model, config["algo"], config.get("shield", False),
                            config.get("shield_wheel_threshold", 0.8), config.get("shield_allow_charge", False))
    rl_label = arguments.label or ("MaskablePPO + 실드" if config.get("shield") else config["algo"])
    env = make_env(transmitter_baud_rate=config["baud_rate"])

    condition = arguments.condition if arguments.condition is not None else choose_condition(env)
    environment_seed = 10_000 + condition
    rule_record = run_episode(env, improved_rule_policy, environment_seed)
    rl_record = run_episode(env, rl_policy, environment_seed)
    print(f"condition {condition}: rule {rule_record['total_reward']:.1f}, RL {rl_record['total_reward']:.1f}")

    figure, axes = plt.subplots(
        5, 1, figsize=(12, 9.5), sharex=True, gridspec_kw={"height_ratios": [1.1, 1, 1, 1, 1.1]}
    )
    action_axis, battery_axis, storage_axis, wheel_axis, reward_axis = axes
    context = rule_record  # 궤도·교신·일식은 같은 조건이라 두 정책이 같다

    shade_context(action_axis, context)
    land_minutes = [minute for minute, on_land in enumerate(context["land"]) if on_land]
    for minute in land_minutes:
        action_axis.add_patch(plt.Rectangle((minute, 2.15), 1, 0.25, color="#8d6e4a", linewidth=0))
    action_axis.text(-1.5, 2.27, "육지 위", ha="right", va="center", fontsize=8, color="#8d6e4a")
    draw_action_strip(action_axis, rule_record, 1.5, f"개선 규칙\n({rule_record['total_reward']:.1f})")
    draw_action_strip(action_axis, rl_record, 0.5, f"{rl_label}\n({rl_record['total_reward']:.1f})")
    action_axis.set_ylim(0, 2.5)
    action_axis.set_yticks([])
    action_axis.grid(False)
    action_axis.set_title(f"한 궤도 동안의 행동과 위성 상태 (평가 조건 {condition}번, 4 Mbit/s)", loc="left")
    legend_handles = [Patch(color=color, label=ACTION_LABELS[name]) for name, color in ACTION_COLORS.items()]
    legend_handles += [Patch(color="#cfe3fb", label="지상국 교신 가능"), Patch(color="#d9d9d9", label="일식 (충전 불가)")]
    action_axis.legend(handles=legend_handles, loc="lower left", bbox_to_anchor=(0, 1.12), ncol=6, fontsize=8)

    for axis, key, ylabel in [(battery_axis, "battery", "배터리 (%)"), (storage_axis, "storage", "저장 공간 (%)"),
                              (wheel_axis, "wheel", "최대 휠 속도 (%)")]:
        shade_context(axis, context)
        axis.step(np.arange(len(rule_record[key])), rule_record[key], where="post", color=RULE_COLOR,
                  linestyle="--", linewidth=1.6, label="개선 규칙")
        axis.step(np.arange(len(rl_record[key])), rl_record[key], where="post", color=RL_COLOR, linewidth=2,
                  label=rl_label)
        axis.set_ylabel(ylabel)
        axis.set_ylim(0, 105)
    wheel_axis.axhline(100, color="#ec4647", linestyle=":", linewidth=1.2)
    wheel_axis.annotate("포화 한계 (실패)", (1, 100), xytext=(0, -10), textcoords="offset points", fontsize=8,
                        color="#ec4647")
    battery_axis.legend(loc="lower left", ncol=2)

    shade_context(reward_axis, context)
    reward_axis.step(np.arange(1, len(rule_record["reward"]) + 1), np.cumsum(rule_record["reward"]), where="post",
                     color=RULE_COLOR, linestyle="--", linewidth=1.6)
    reward_axis.step(np.arange(1, len(rl_record["reward"]) + 1), np.cumsum(rl_record["reward"]), where="post",
                     color=RL_COLOR, linewidth=2)
    reward_axis.set_ylabel("누적 보상")
    reward_axis.set_xlabel("시간 (분)")
    reward_axis.set_xlim(-0.5, 96)
    for axis in axes[1:]:
        axis.yaxis.label.set_color("#191919")
    figure.text(0.01, 0.005, "배경: 연한 파랑 = 지상국 교신 가능, 회색 = 일식. 누적 보상은 지상국에 내려보낸 육지 데이터(10 Mbit = 1).",
                fontsize=8, color=TEXT_SECONDARY)
    figure.tight_layout()
    save_figure(figure, f"08_timeline_condition{condition}.png")


if __name__ == "__main__":
    main()
