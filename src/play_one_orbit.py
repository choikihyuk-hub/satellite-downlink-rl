"""저장된 정책(학습된 모델 또는 규칙)으로 한 궤도(95분)를 실행하고 결과를 표와 그래프로 보여 준다. (학습 없음)

예시:
    python play_one_orbit.py                          # 최종 모델, 평가 조건 2번
    python play_one_orbit.py --policy ppo --seed 10005
    python play_one_orbit.py --policy all             # 모든 정책을 같은 궤도에서 비교
    python play_one_orbit.py --policy ../results_v2/<실행 폴더>/checkpoints/model_20000_steps.zip

결과
    터미널: 요약 표 (--every-minute 를 붙이면 1분마다 상태 표도)
    그래프: figures/play/<정책>_seed<N>.png, figures/play/all_seed<N>.png  (VS Code에서 경로를 Ctrl+클릭하면 열림)

VS Code: 실행 및 디버그(Ctrl+Shift+D)에서 "1. 한 궤도 실행 (정책 선택)"을 고르고 F5
"""

import argparse
import os
import shutil
import subprocess
import unicodedata

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from figure_style import FIGURE_DIRECTORY
from make_timeline import ACTION_COLORS, ACTION_LABELS, draw_action_strip, run_episode, shade_context
from policies import BASELINE_POLICIES
from run_model import find_config, make_policy
from sat_env import ACTION_NAMES, make_env

# 어느 폴더에서 실행해도 찾을 수 있도록 이 파일 위치 기준의 절대 경로를 쓴다
RESULTS = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results_v2"))
PLAY_FIGURE_DIRECTORY = os.path.join(FIGURE_DIRECTORY, "play")
# 이름 → 저장된 모델 (보고서 표의 정책들. seed 0 실행, 최종 모델은 seed 1)
POLICY_CHOICES = {
    "final": f"{RESULTS}/maskable_ppo_baud4e6_seed1_lr1e-03_gamma0.95_ent0.01_clip0.1_shield70dc_300k/model.zip",
    "maskable_ppo_shield70": f"{RESULTS}/maskable_ppo_baud4e6_seed0_shield70/model.zip",
    "maskable_ppo": f"{RESULTS}/maskable_ppo_baud4e6_seed0/model.zip",
    "ppo": f"{RESULTS}/ppo_baud4e6_seed0/model.zip",
    "a2c": f"{RESULTS}/a2c_baud4e6_seed0/model.zip",
    "dqn": f"{RESULTS}/dqn_baud4e6_seed0/model.zip",
    "q_learning": f"{RESULTS}/q_learning_baud4e6_seed0/q_table.npy",
    "improved_rule": "improved_rule",
    "simple_rule": "simple_rule",
    "random": "random",
}
DISPLAY_NAMES = {
    "final": "최종 모델", "maskable_ppo_shield70": "MaskablePPO + 실드 70%", "maskable_ppo": "MaskablePPO",
    "ppo": "PPO", "a2c": "A2C", "dqn": "DQN", "q_learning": "Q-learning",
    "improved_rule": "개선 규칙", "simple_rule": "단순 규칙", "random": "Random",
}
SUCCESS_COLOR, FAILURE_COLOR = "#2e86ab", "#e24d4d"


def load_policy(policy_name_or_path: str):
    """이름(POLICY_CHOICES) 또는 model.zip / q_table.npy 경로 → (observation → 행동 함수, 전송 속도)."""
    target = POLICY_CHOICES.get(policy_name_or_path, policy_name_or_path)
    if target == "random":
        random_generator = np.random.default_rng(0)
        return lambda observation: int(random_generator.integers(len(ACTION_NAMES))), 4e6
    if target in BASELINE_POLICIES:
        return BASELINE_POLICIES[target], 4e6
    config = find_config(target)
    policy = make_policy(target, config["algo"], config.get("shield", False),
                         config.get("shield_wheel_threshold", 0.8), config.get("shield_allow_charge", False))
    return policy, config["baud_rate"]


def display_name(policy_name_or_path: str) -> str:
    if policy_name_or_path in DISPLAY_NAMES:
        return DISPLAY_NAMES[policy_name_or_path]
    path_parts = os.path.normpath(policy_name_or_path).split(os.sep)
    return path_parts[-3] + "/" + path_parts[-1] if "checkpoints" in path_parts else path_parts[-2]


def play(policy_name_or_path: str, environment_seed: int) -> dict:
    policy, baud_rate = load_policy(policy_name_or_path)
    record = run_episode(make_env(transmitter_baud_rate=baud_rate), policy, environment_seed)
    record["name"] = display_name(policy_name_or_path)
    record["minutes"] = len(record["action"])
    record["action_counts"] = {action_name: record["action"].count(action_name) for action_name in ACTION_NAMES}
    return record


def result_text(record: dict) -> str:
    return f"고장 ({record['minutes']}분)" if record["failed"] else "성공"


def pad(text: str, width: int, align: str = "left") -> str:
    """한글은 터미널에서 2칸을 차지하므로 화면 폭 기준으로 공백을 채워 표 열을 맞춘다."""
    screen_width = sum(2 if unicodedata.east_asian_width(character) in "WF" else 1 for character in text)
    spaces = " " * max(width - screen_width, 0)
    return spaces + text if align == "right" else text + spaces


def print_summary_table(records: list[dict], environment_seed: int) -> None:
    print(f"\n[ 환경 seed {environment_seed} 결과 ]  보상 1 = 지상국에 내려보낸 육지 데이터 10 Mbit")
    columns = [("정책", 24, "left"), ("보상", 6, "right"), ("결과", 11, "left"), ("Scan", 4, "right"),
               ("Charge", 6, "right"), ("Downlink", 8, "right"), ("Desat", 5, "right")]
    print("| " + " | ".join(pad(title, width, align) for title, width, align in columns) + " |")
    print("|" + "|".join("-" * (width + 2) for _, width, _ in columns) + "|")
    for record in records:
        counts = record["action_counts"]
        cells = [record["name"], f"{record['total_reward']:.1f}", result_text(record), str(counts["scan"]),
                 str(counts["charge"]), str(counts["downlink"]), str(counts["desat"])]
        print("| " + " | ".join(pad(cell, width, align) for cell, (_, width, align) in zip(cells, columns)) + " |")


def print_every_minute_table(record: dict) -> None:
    print(f"\n[ {record['name']}: 1분마다 상태 ]")
    print("|  분 | 행동     | 배터리 | 저장 공간 | 휠 속도 | 교신 | 누적 보상 |")
    print("|-----|----------|--------|-----------|---------|------|-----------|")
    cumulative_reward = np.cumsum(record["reward"])
    for minute in range(record["minutes"]):
        print(f"| {minute + 1:3d} | {record['action'][minute]:<8s} | {record['battery'][minute]:5.0f}% | "
              f"{record['storage'][minute]:8.0f}% | {record['wheel'][minute]:6.0f}% | "
              f"{'O' if record['ground_station'][minute] else ' ':^4s} | {cumulative_reward[minute]:9.1f} |")


def save_single_policy_figure(record: dict, environment_seed: int, file_stem: str) -> str:
    """행동 띠 + 배터리·저장 공간·휠 속도 + 누적 보상."""
    figure, axes = plt.subplots(4, 1, figsize=(11, 7.5), sharex=True, gridspec_kw={"height_ratios": [0.6, 1, 1, 1]})
    action_axis, resource_axis, wheel_axis, reward_axis = axes
    for axis in axes:
        shade_context(axis, record)
    draw_action_strip(action_axis, record, 0.5, "")
    action_axis.set_ylim(0, 1)
    action_axis.set_yticks([])
    action_axis.grid(False)
    action_axis.set_title(f"{record['name']}  |  환경 seed {environment_seed}  |  총 보상 {record['total_reward']:.1f}  |  "
                          f"{result_text(record)}", loc="left", fontsize=11, fontweight="bold")
    legend_handles = [Patch(color=color, label=ACTION_LABELS[name]) for name, color in ACTION_COLORS.items()]
    legend_handles += [Patch(color="#cfe3fb", label="지상국 교신 가능"), Patch(color="#d9d9d9", label="일식")]
    action_axis.legend(handles=legend_handles, loc="lower left", bbox_to_anchor=(0, 1.25), ncol=6, fontsize=8, frameon=False)

    minutes = np.arange(record["minutes"])
    resource_axis.step(minutes, record["battery"], where="post", color="#2e9e5b", linewidth=2, label="배터리")
    resource_axis.step(minutes, record["storage"], where="post", color="#6c7a89", linewidth=2, label="저장 공간")
    resource_axis.set_ylim(0, 105)
    resource_axis.set_ylabel("%")
    resource_axis.legend(loc="upper right", fontsize=8, ncol=2)
    wheel_axis.step(minutes, record["wheel"], where="post", color="#e24d8b", linewidth=2, label="최대 휠 속도")
    wheel_axis.axhline(100, color=FAILURE_COLOR, linestyle=":", linewidth=1.2)
    wheel_axis.set_ylim(0, 110)
    wheel_axis.set_ylabel("휠 속도 (%)")
    reward_axis.step(np.arange(1, record["minutes"] + 1), np.cumsum(record["reward"]), where="post", color="#d99500", linewidth=2.2)
    reward_axis.set_ylabel("누적 보상")
    reward_axis.set_xlabel("시간 (분)")
    reward_axis.set_xlim(-0.5, 96)
    figure.tight_layout()
    output_path = os.path.join(PLAY_FIGURE_DIRECTORY, f"{file_stem}_seed{environment_seed}.png")
    figure.savefig(output_path, dpi=120)
    plt.close(figure)
    return output_path


def save_comparison_figure(records: list[dict], environment_seed: int) -> str:
    """정책별 총 보상(성공/고장 색) + 행동 비율."""
    records = sorted(records, key=lambda record: record["total_reward"])
    names = [record["name"] for record in records]
    figure, (reward_axis, action_axis) = plt.subplots(1, 2, figsize=(12, 5.5), gridspec_kw={"width_ratios": [1.2, 1]})
    colors = [FAILURE_COLOR if record["failed"] else SUCCESS_COLOR for record in records]
    bars = reward_axis.barh(names, [record["total_reward"] for record in records], color=colors)
    for bar, record in zip(bars, records):
        reward_axis.text(bar.get_width() + 2, bar.get_y() + bar.get_height() / 2,
                         f"{record['total_reward']:.1f}  {result_text(record)}", va="center", fontsize=9)
    reward_axis.set_xlim(0, max(record["total_reward"] for record in records) * 1.35 + 1)
    reward_axis.set_xlabel("총 보상 (10 Mbit = 1)")
    reward_axis.set_title(f"같은 궤도(환경 seed {environment_seed})에서의 총 보상", loc="left", fontsize=11, fontweight="bold")
    reward_axis.legend(handles=[Patch(color=SUCCESS_COLOR, label="1궤도 완료"), Patch(color=FAILURE_COLOR, label="고장")],
                       loc="lower right", fontsize=8)
    left = np.zeros(len(records))
    for action_name in ACTION_NAMES:
        counts = np.array([record["action_counts"][action_name] for record in records])
        action_axis.barh(names, counts, left=left, color=ACTION_COLORS[action_name], label=ACTION_LABELS[action_name])
        left += counts
    action_axis.set_yticklabels([])
    action_axis.set_xlabel("고른 횟수 (분)")
    action_axis.set_title("행동 구성", loc="left", fontsize=11, fontweight="bold")
    action_axis.legend(loc="lower center", bbox_to_anchor=(0.5, -0.28), ncol=2, fontsize=8, frameon=False)
    figure.tight_layout()
    output_path = os.path.join(PLAY_FIGURE_DIRECTORY, f"all_seed{environment_seed}.png")
    figure.savefig(output_path, dpi=120)
    plt.close(figure)
    return output_path


def show_figure(figure_path: str) -> None:
    """그래프 경로를 출력하고, VS Code 안에서 실행 중이면 그래프를 편집기 탭으로 바로 연다."""
    figure_path = os.path.abspath(figure_path)
    print(f"\n그래프: {figure_path}", flush=True)
    running_inside_vscode = os.environ.get("TERM_PROGRAM") == "vscode" and "VSCODE_IPC_HOOK_CLI" in os.environ
    vscode_command = shutil.which("code")
    if running_inside_vscode and vscode_command:
        subprocess.run([vscode_command, "--reuse-window", figure_path], check=False)
        print("(VS Code 편집기 탭에 그래프를 열었습니다)")


def compare_all_policies(environment_seed: int) -> None:
    """모든 정책을 같은 궤도에서 실행해 요약 표를 출력하고 비교 그래프를 저장한다."""
    os.makedirs(PLAY_FIGURE_DIRECTORY, exist_ok=True)
    records = []
    for policy_name in POLICY_CHOICES:
        print(f"실행 중: {DISPLAY_NAMES[policy_name]}", flush=True)
        records.append(play(policy_name, environment_seed))
    print_summary_table(records, environment_seed)
    figure_path = save_comparison_figure(records, environment_seed)
    show_figure(figure_path)


def run_single_policy(policy_name_or_path: str, environment_seed: int, every_minute: bool = True) -> None:
    """정책 하나를 실행해 표를 출력하고 그래프를 저장한다."""
    os.makedirs(PLAY_FIGURE_DIRECTORY, exist_ok=True)
    record = play(policy_name_or_path, environment_seed)
    if every_minute:
        print_every_minute_table(record)
    print_summary_table([record], environment_seed)
    file_stem = policy_name_or_path if policy_name_or_path in POLICY_CHOICES else "model"
    figure_path = save_single_policy_figure(record, environment_seed, file_stem)
    show_figure(figure_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", default="final", help=f"{', '.join(POLICY_CHOICES)}, all, 또는 model.zip / q_table.npy 경로")
    parser.add_argument("--seed", type=int, default=10_002,
                        help="궤도·날짜·초기 상태를 정하는 seed. 10000~10019 = 평가 조건 0~19번 (기본: 2번)")
    parser.add_argument("--every-minute", action="store_true", help="1분마다 상태 표도 출력")
    arguments = parser.parse_args()
    if arguments.policy == "all":
        compare_all_policies(arguments.seed)
    else:
        run_single_policy(arguments.policy, arguments.seed, arguments.every_minute)


if __name__ == "__main__":
    main()
