"""보고서의 결과 표를 저장된 평가 기록에서 바로 다시 계산해 표와 그래프로 보여 준다. (실행·학습 없음, 몇 초)

각 정책: 학습 seed 3개(0, 1, 2)로 따로 학습한 모델 × 같은 평가 조건 20개(환경 seed 10000~10019) = 60 에피소드
규칙 기반·Random은 학습이 없어서 20 에피소드

VS Code: 이 파일을 열고 오른쪽 위 ▶ 버튼
터미널:  python show_report_results.py

결과
    터미널: 정책별 평균 보상 ± seed 표준편차, 성공률, 실패 원인
    그래프: figures/play/report_results_<전송 속도>.png (VS Code에서 실행하면 편집기 탭에 자동으로 열림)

다운링크 대역폭 실험을 보려면 아래 BAUD_RATE를 "2e6" 또는 "1e6"으로 바꿔서 다시 ▶
"""

import os
import statistics

import matplotlib.pyplot as plt
import pandas as pd

from figure_style import FIGURE_DIRECTORY, pad, show_figure

# 다운링크 전송 속도: "4e6" (기본, 4 Mbit/s), "2e6", "1e6"
BAUD_RATE = "4e6"

RESULTS = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results_v2"))
TRAINING_SEEDS = [0, 1, 2]
# (표시 이름, 실행 폴더 이름 형식). {seed}가 있으면 학습 seed 3개, 없으면 학습 없는 정책
POLICIES = [
    ("최종 모델", "maskable_ppo_baud{baud}_seed{seed}_lr1e-03_gamma0.95_ent0.01_clip0.1_shield70dc_300k"),
    ("MaskablePPO + 실드 70%", "maskable_ppo_baud{baud}_seed{seed}_shield70"),
    ("MaskablePPO", "maskable_ppo_baud{baud}_seed{seed}"),
    ("개선 규칙", "improved_rule_baud{baud}"),
    ("PPO", "ppo_baud{baud}_seed{seed}"),
    ("단순 규칙", "simple_rule_baud{baud}"),
    ("Q-learning", "q_learning_baud{baud}_seed{seed}"),
    ("A2C", "a2c_baud{baud}_seed{seed}"),
    ("DQN", "dqn_baud{baud}_seed{seed}"),
    ("Random", "random_baud{baud}"),
]
LEARNED_COLOR, RULE_COLOR, FINAL_COLOR = "#2e86ab", "#6c7a89", "#f2a13b"


def load_policy_results(run_name_pattern: str) -> dict | None:
    """학습 seed별 eval_episodes.csv를 읽어 평균 보상·성공률·실패 원인을 계산한다. 결과가 없으면 None."""
    seeds = TRAINING_SEEDS if "{seed}" in run_name_pattern else [None]
    seed_mean_rewards, all_episodes = [], []
    for seed in seeds:
        run_name = run_name_pattern.format(baud=BAUD_RATE, seed=seed)
        csv_path = os.path.join(RESULTS, run_name, "eval_episodes.csv")
        if not os.path.exists(csv_path):
            return None
        episodes = pd.read_csv(csv_path)
        seed_mean_rewards.append(episodes["reward"].mean())
        all_episodes.append(episodes)
    episodes = pd.concat(all_episodes)
    return {
        "mean_reward": statistics.mean(seed_mean_rewards),
        "seed_std": statistics.stdev(seed_mean_rewards) if len(seed_mean_rewards) > 1 else None,
        "seed_mean_rewards": seed_mean_rewards,
        "success_rate": episodes["success"].mean(),
        "battery_failures": int((episodes["failure_cause"] == 1).sum()),
        "wheel_failures": int((episodes["failure_cause"] == 2).sum()),
        "episode_count": len(episodes),
        "is_learned": "{seed}" in run_name_pattern,
    }


def print_results_table(rows: list[tuple[str, dict]]) -> None:
    print(f"\n[ 보고서 결과: 다운링크 {float(BAUD_RATE) / 1e6:g} Mbit/s, 같은 평가 조건 20개 ]")
    print("보상 1 = 지상국에 내려보낸 육지 데이터 10 Mbit.  ± = 학습 seed 3개 사이의 표준편차\n")
    columns = [("정책", 24, "left"), ("평균 보상", 10, "right"), ("성공률", 6, "right"), ("배터리 방전", 11, "right"),
               ("휠 포화", 8, "right"), ("seed별 평균 (0 / 1 / 2)", 24, "left")]
    print("| " + " | ".join(pad(title, width, align) for title, width, align in columns) + " |")
    print("|" + "|".join("-" * (width + 2) for _, width, _ in columns) + "|")
    for name, result in rows:
        reward_text = f"{result['mean_reward']:.1f}" + (f" ± {result['seed_std']:.1f}" if result["seed_std"] is not None else "")
        per_seed_text = " / ".join(f"{value:.1f}" for value in result["seed_mean_rewards"]) if result["is_learned"] else "(학습 없음)"
        total = result["episode_count"]
        cells = [name, reward_text, f"{result['success_rate']:.0%}", f"{result['battery_failures']} / {total}",
                 f"{result['wheel_failures']} / {total}", per_seed_text]
        print("| " + " | ".join(pad(cell, width, align) for cell, (_, width, align) in zip(cells, columns)) + " |")


def save_results_figure(rows: list[tuple[str, dict]]) -> str:
    rows = list(reversed(rows))  # 그래프는 위에서부터 높은 순
    names = [name for name, _ in rows]
    colors = [FINAL_COLOR if name == "최종 모델" else (LEARNED_COLOR if result["is_learned"] else RULE_COLOR)
              for name, result in rows]
    figure, (reward_axis, success_axis) = plt.subplots(1, 2, figsize=(12, 5.5), gridspec_kw={"width_ratios": [1.6, 1]})

    means = [result["mean_reward"] for _, result in rows]
    reward_axis.barh(names, means, color=colors)
    for index, (_, result) in enumerate(rows):
        if result["seed_std"] is not None:  # 학습 seed가 있는 정책만 표준편차 선을 그린다
            reward_axis.errorbar(result["mean_reward"], index, xerr=result["seed_std"], color="#333333",
                                 capsize=3, elinewidth=1)
    for index, (_, result) in enumerate(rows):
        label = f"{result['mean_reward']:.1f}" + (f" ± {result['seed_std']:.1f}" if result["seed_std"] is not None else "")
        reward_axis.text(result["mean_reward"] + (result["seed_std"] or 0) + 2, index, label, va="center", fontsize=9)
    reward_axis.set_xlim(0, max(means) * 1.3)
    reward_axis.set_xlabel("평균 보상 (10 Mbit = 1)")
    reward_axis.set_title("평균 보상 (막대 끝 선 = 학습 seed 3개의 표준편차)", loc="left", fontsize=11, fontweight="bold")

    success_rates = [result["success_rate"] * 100 for _, result in rows]
    success_axis.barh(names, success_rates, color=colors)
    for index, value in enumerate(success_rates):
        success_axis.text(value + 1, index, f"{value:.0f}%", va="center", fontsize=9)
    success_axis.axvline(95, color="#e24d4d", linestyle=":", linewidth=1.2)
    success_axis.text(95, len(rows) - 0.4, " 이론상 상한 95%", color="#e24d4d", fontsize=8, va="bottom")
    success_axis.set_xlim(0, 110)
    success_axis.set_yticklabels([])
    success_axis.set_xlabel("성공률 (%)")
    success_axis.set_title("성공률 (1궤도 고장 없이 완료)", loc="left", fontsize=11, fontweight="bold")

    figure.suptitle(f"보고서 결과: 다운링크 {float(BAUD_RATE) / 1e6:g} Mbit/s, 학습 seed 3개 × 평가 조건 20개",
                    x=0.01, ha="left", fontsize=12, fontweight="bold")
    figure.text(0.01, 0.005, "주황 = 최종 모델, 파랑 = 학습된 정책, 회색 = 규칙 기반·Random (학습 없음)", fontsize=8, color="#666666")
    figure.tight_layout(rect=(0, 0.02, 1, 0.95))
    output_directory = os.path.join(FIGURE_DIRECTORY, "play")
    os.makedirs(output_directory, exist_ok=True)
    output_path = os.path.join(output_directory, f"report_results_{BAUD_RATE}.png")
    figure.savefig(output_path, dpi=120)
    plt.close(figure)
    return output_path


def main() -> None:
    rows = []
    for name, run_name_pattern in POLICIES:
        result = load_policy_results(run_name_pattern)
        if result is not None:  # 대역폭 2e6·1e6에는 실드·최종 모델 실험이 없다
            rows.append((name, result))
    rows.sort(key=lambda row: row[1]["mean_reward"], reverse=True)
    print_results_table(rows)
    show_figure(save_results_figure(rows))


if __name__ == "__main__":
    main()
