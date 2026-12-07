"""results_v2/ 의 기록으로 보고서·발표용 그림을 만든다 (환경을 다시 돌리지 않음).

실행: python make_figures.py   → figures/*.png

그림 목록
    01_learning_curves.png         알고리즘 5개 학습 곡선 (4 Mbit/s, seed 평균)
    02_algorithm_comparison.png    평가 보상·성공률 비교
    03_bandwidth.png               대역폭별 평가 보상
    04_success_improvement.png     실드·벌점 등 성공률 개선 실험
    05_hyperparameter_lr_gamma.png MaskablePPO + 실드 70%의 learning rate, γ
    06_algorithm_hyperparameters.png 알고리즘별 핵심 hyperparameter
    07_episode_length.png          에피소드 길이 변화와 평가 결과(성공/실패 원인)
"""

import csv
import os
import re
import statistics
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from figure_style import ALGORITHM_STYLES, BASELINE_STYLES, TEXT_SECONDARY, save_figure

RESULTS_DIRECTORY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results_v2")
TOTAL_TIMESTEPS = 100_000
BIN_STEPS = 2_000
SMOOTH_BINS = 5
RUN_NAME_PATTERN = re.compile(r"^(?P<key>.+?)_baud(?P<baud>[0-9.e]+?)(?:_seed(?P<seed>\d+))?(?:_(?P<variant>.+))?$")


# ---------------------------------------------------------------------------
# 데이터 읽기
# ---------------------------------------------------------------------------
def read_csv_rows(csv_path: str) -> list[dict]:
    if not os.path.exists(csv_path):
        return []
    with open(csv_path, newline="") as csv_file:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(csv_file)]


def load_runs() -> dict:
    """{(key, baud, variant): [ {seed, train, eval}, ... ]}"""
    groups = defaultdict(list)
    for run_name in sorted(os.listdir(RESULTS_DIRECTORY)):
        match = RUN_NAME_PATTERN.match(run_name)
        if not match or run_name == "logs":
            continue
        run_directory = os.path.join(RESULTS_DIRECTORY, run_name)
        groups[(match["key"], match["baud"], match["variant"] or "")].append({
            "seed": int(match["seed"]) if match["seed"] else None,
            "train": read_csv_rows(os.path.join(run_directory, "train_episodes.csv")),
            "eval": read_csv_rows(os.path.join(run_directory, "eval_episodes.csv")),
        })
    return groups


RUNS = load_runs()


def finished_runs(key: str, baud: str = "4e6", variant: str = "") -> list[dict]:
    return [run for run in RUNS.get((key, baud, variant), []) if run["eval"]]


def evaluation_summary(key: str, baud: str = "4e6", variant: str = "") -> dict | None:
    """seed별 평균 보상의 평균 ± 표준편차, 전체 성공률, 실패 원인 개수."""
    runs = finished_runs(key, baud, variant)
    if not runs:
        return None
    seed_means = [statistics.mean(row["reward"] for row in run["eval"]) for run in runs]
    all_rows = [row for run in runs for row in run["eval"]]
    return {
        "reward": statistics.mean(seed_means),
        "spread": statistics.stdev(seed_means) if len(seed_means) > 1 else 0.0,
        "success": statistics.mean(row["success"] for row in all_rows),
        "battery_failures": sum(row["failure_cause"] == 1 for row in all_rows) / len(all_rows),
        "wheel_failures": sum(row["failure_cause"] == 2 for row in all_rows) / len(all_rows),
        "episode_length": statistics.mean(row["length"] for row in all_rows),
        "seeds": len(runs),
    }


def seed_averaged_curve(runs: list[dict], value_column: str, total_timesteps: int = TOTAL_TIMESTEPS):
    """2,000 스텝 구간 평균 → seed 평균 → 5구간 이동평균."""
    bin_count = int(np.ceil(total_timesteps / BIN_STEPS))
    per_seed = []
    for run in runs:
        sums, counts = np.zeros(bin_count), np.zeros(bin_count)
        for row in run["train"]:
            bin_index = min(bin_count - 1, int(row["total_steps"] // BIN_STEPS))
            sums[bin_index] += row[value_column]
            counts[bin_index] += 1
        with np.errstate(invalid="ignore"):
            per_seed.append(np.where(counts > 0, sums / np.maximum(counts, 1), np.nan))
    averaged = np.nanmean(np.array(per_seed), axis=0)
    smoothed = np.array([
        np.nanmean(averaged[max(0, index - SMOOTH_BINS + 1): index + 1]) for index in range(bin_count)
    ])
    steps = (np.arange(bin_count) + 0.5) * BIN_STEPS
    valid = ~np.isnan(smoothed)
    return steps[valid], smoothed[valid]


def label_bars(axis, bars, values, value_format="{:.1f}", offsets=None):
    for index, (bar, value) in enumerate(zip(bars, values)):
        offset = offsets[index] if offsets is not None else 0
        axis.annotate(
            value_format.format(value),
            (bar.get_x() + bar.get_width() / 2, bar.get_height() + offset),
            xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, color="#191919",
        )


# ---------------------------------------------------------------------------
# 그림
# ---------------------------------------------------------------------------
def spread_label_positions(values: list[float], minimum_gap: float) -> list[float]:
    """오른쪽 끝 이름표가 겹치지 않도록 y 위치를 위아래로 벌린다."""
    order = np.argsort(values)
    positions = np.array(values, dtype=float)
    for previous, current in zip(order[:-1], order[1:]):
        if positions[current] - positions[previous] < minimum_gap:
            positions[current] = positions[previous] + minimum_gap
    return positions.tolist()


def figure_learning_curves():
    figure, axis = plt.subplots(figsize=(8.5, 4.8))
    end_labels = []
    for key, style in ALGORITHM_STYLES.items():
        runs = [run for run in RUNS.get((key, "4e6", ""), []) if run["train"]]
        if not runs:
            continue
        steps, values = seed_averaged_curve(runs, "reward")
        axis.plot(steps, values, color=style["color"])
        end_labels.append((style["label"], steps[-1], values[-1], style["color"]))
    label_positions = spread_label_positions([label[2] for label in end_labels], minimum_gap=3.5)
    for (label, step, value, color), label_y in zip(end_labels, label_positions):
        axis.annotate(label, (step, value), xytext=(step + 1500, label_y), va="center", fontsize=8.5,
                      color="#191919", arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.8})
    for key in ["improved_rule", "simple_rule"]:
        summary = evaluation_summary(key)
        if summary:
            style = BASELINE_STYLES[key]
            axis.axhline(summary["reward"], color=style["color"], linestyle="--", linewidth=1.3,
                         label=f"{style['label']} (평가 {summary['reward']:.1f})")
    axis.set_xlim(0, TOTAL_TIMESTEPS * 1.15)
    axis.set_ylim(0, 90)
    axis.set_xlabel("학습 스텝")
    axis.set_ylabel("에피소드 보상 (육지 데이터 10 Mbit = 1)")
    axis.set_title("학습 곡선: 알고리즘 5개 (4 Mbit/s, seed 3개 평균, 학습 중 탐험 포함)")
    axis.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{int(value / 1000)}k"))
    axis.legend(loc="center right", bbox_to_anchor=(1.0, 0.58), title="비교 기준 (가로 점선)", title_fontsize=8)
    save_figure(figure, "01_learning_curves.png")


def figure_algorithm_comparison():
    entries = []
    for key, style in ALGORITHM_STYLES.items():
        summary = evaluation_summary(key)
        if summary:
            entries.append((style["label"], style["color"], summary))
    for key, style in BASELINE_STYLES.items():
        summary = evaluation_summary(key)
        if summary:
            entries.append((style["label"], style["color"], summary))
    entries.sort(key=lambda entry: entry[2]["reward"], reverse=True)

    figure, (reward_axis, success_axis) = plt.subplots(1, 2, figsize=(11, 4.2))
    labels = [entry[0] for entry in entries]
    colors = [entry[1] for entry in entries]
    rewards = [entry[2]["reward"] for entry in entries]
    spreads = [entry[2]["spread"] for entry in entries]
    successes = [entry[2]["success"] * 100 for entry in entries]
    positions = np.arange(len(entries))

    bars = reward_axis.bar(positions, rewards, color=colors, width=0.7, edgecolor="white", linewidth=2,
                           yerr=spreads, error_kw={"ecolor": TEXT_SECONDARY, "capsize": 3, "linewidth": 1})
    label_bars(reward_axis, bars, rewards, offsets=spreads)
    reward_axis.set_xticks(positions, labels, rotation=30, ha="right")
    reward_axis.set_ylabel("평가 보상 (평균 ± seed 표준편차)")
    reward_axis.set_title("평가 보상")

    bars = success_axis.bar(positions, successes, color=colors, width=0.7, edgecolor="white", linewidth=2)
    label_bars(success_axis, bars, successes, value_format="{:.0f}%")
    success_axis.set_xticks(positions, labels, rotation=30, ha="right")
    success_axis.set_ylabel("성공률 (%)")
    success_axis.set_ylim(0, 105)
    success_axis.set_title("성공률 (실패 없이 1궤도 완료)")
    figure.suptitle("알고리즘 비교 (4 Mbit/s, 같은 평가 조건 20개, 기본 hyperparameter)", fontsize=12, fontweight="bold")
    figure.tight_layout()
    save_figure(figure, "02_algorithm_comparison.png")


def figure_bandwidth():
    bandwidths = ["1e6", "2e6", "4e6"]
    x_values = [1, 2, 4]
    figure, axis = plt.subplots(figsize=(7, 4.5))
    series = [("maskable_ppo", ALGORITHM_STYLES["maskable_ppo"], "-"), ("ppo", ALGORITHM_STYLES["ppo"], "-"),
              ("dqn", ALGORITHM_STYLES["dqn"], "-"), ("improved_rule", BASELINE_STYLES["improved_rule"], "--"),
              ("simple_rule", BASELINE_STYLES["simple_rule"], "--")]
    for key, style, line_style in series:
        summaries = [evaluation_summary(key, baud) for baud in bandwidths]
        if not all(summaries):
            continue
        rewards = [summary["reward"] for summary in summaries]
        spreads = [summary["spread"] for summary in summaries]
        axis.errorbar(x_values, rewards, yerr=spreads, color=style["color"], linestyle=line_style, marker="o",
                      markersize=6, capsize=3, label=style["label"])
        axis.annotate(f"{rewards[-1]:.1f}", (x_values[-1], rewards[-1]), xytext=(6, 0), textcoords="offset points",
                      va="center", fontsize=8)
    axis.set_xticks(x_values, ["1 Mbit/s", "2 Mbit/s", "4 Mbit/s"])
    axis.set_xlabel("다운링크 전송 속도 (대역폭)")
    axis.set_ylabel("평가 보상")
    axis.set_title("대역폭에 따른 성능 (seed 3개, 평균 ± 표준편차)")
    axis.legend(loc="upper left")
    save_figure(figure, "03_bandwidth.png")


SUCCESS_VARIANTS = [
    ("ppo", "", "PPO"),
    ("ppo", "fp100", "PPO\n+벌점 -100"),
    ("maskable_ppo", "", "MaskablePPO"),
    ("maskable_ppo", "fp100", "MaskablePPO\n+벌점 -100"),
    ("maskable_ppo", "shield", "MaskablePPO\n+실드 80%"),
    ("maskable_ppo", "shield70", "MaskablePPO\n+실드 70%"),
    ("maskable_ppo", "shield70dc", "MaskablePPO\n+개선 실드"),
    ("maskable_ppo", "lr1e-03_gamma0.95_ent0.01_clip0.1_shield70dc", "개선 실드\n+최적 조합"),
    ("maskable_ppo", "lr1e-03_gamma0.95_ent0.01_clip0.1_shield70dc_300k", "개선 실드\n+최적 조합\n(30만 스텝)"),
    ("improved_rule", "", "개선 규칙"),
]


def figure_success_improvement():
    entries = []
    for key, variant, label in SUCCESS_VARIANTS:
        summary = evaluation_summary(key, "4e6", variant)
        if summary:
            color = ALGORITHM_STYLES.get(key, BASELINE_STYLES.get(key))["color"]
            entries.append((label, color, summary))
    positions = np.arange(len(entries))
    figure, (reward_axis, outcome_axis) = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True)
    rewards = [entry[2]["reward"] for entry in entries]
    spreads = [entry[2]["spread"] for entry in entries]
    bars = reward_axis.bar(positions, rewards, color=[entry[1] for entry in entries], width=0.7, edgecolor="white",
                           linewidth=2, yerr=spreads, error_kw={"ecolor": TEXT_SECONDARY, "capsize": 3, "linewidth": 1})
    label_bars(reward_axis, bars, rewards, offsets=spreads)
    reward_axis.set_ylabel("평가 보상")
    reward_axis.set_title("보상")

    success = np.array([entry[2]["success"] for entry in entries]) * 100
    battery = np.array([entry[2]["battery_failures"] for entry in entries]) * 100
    wheel = np.array([entry[2]["wheel_failures"] for entry in entries]) * 100
    outcome_axis.bar(positions, success, color="#008a17", width=0.7, edgecolor="white", linewidth=2, label="성공")
    outcome_axis.bar(positions, wheel, bottom=success, color="#ec4647", width=0.7, edgecolor="white", linewidth=2,
                     label="휠 포화 실패", hatch="//")
    outcome_axis.bar(positions, battery, bottom=success + wheel, color="#f2a600", width=0.7, edgecolor="white",
                     linewidth=2, label="배터리 방전 실패", hatch="..")
    for position, value in zip(positions, success):
        outcome_axis.annotate(f"{value:.0f}%", (position, value / 2), ha="center", va="center", fontsize=8, color="white",
                              fontweight="bold")
    outcome_axis.axhline(95, color="#191919", linestyle=":", linewidth=1.4)
    outcome_axis.set_ylim(0, 105)
    outcome_axis.set_ylabel("평가 에피소드 비율 (%)")
    outcome_axis.set_title("성공률과 실패 원인  (점선 = 이론상 상한 95%: 평가 조건 8번은 어떤 행동으로도 실패)")
    outcome_axis.set_xticks(positions, [entry[0] for entry in entries], fontsize=8)
    outcome_axis.legend(loc="upper left", ncol=3, bbox_to_anchor=(0, -0.28))
    figure.suptitle("성공률 개선 실험 (4 Mbit/s, seed 3개)", fontsize=12, fontweight="bold")
    figure.tight_layout()
    save_figure(figure, "04_success_improvement.png")


def figure_lr_gamma():
    base = "shield70"
    groups = [
        ("learning rate", [("lr1e-04_shield70", "1e-4"), (base, "3e-4\n(기본)"), ("lr1e-03_shield70", "1e-3")]),
        ("할인율 γ", [("gamma0.95_shield70", "0.95"), (base, "0.99\n(기본)"), ("gamma0.999_shield70", "0.999")]),
    ]
    # 차이가 작아서 y축을 0에서 시작하지 않는다 → 막대 대신 점(평균) + 오차 막대(seed 표준편차)로 그린다
    figure, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    base_color = ALGORITHM_STYLES["maskable_ppo"]["color"]
    for axis, (title, variants) in zip(axes, groups):
        summaries = [evaluation_summary("maskable_ppo", "4e6", variant) for variant, _ in variants]
        labels = [label for (_, label), summary in zip(variants, summaries) if summary]
        summaries = [summary for summary in summaries if summary]
        rewards = [summary["reward"] for summary in summaries]
        spreads = [summary["spread"] for summary in summaries]
        positions = np.arange(len(labels))
        axis.plot(positions, rewards, color=base_color, linewidth=1.2, alpha=0.5)
        for position, reward, spread, label in zip(positions, rewards, spreads, labels):
            is_default = "기본" in label
            axis.errorbar(position, reward, yerr=spread, fmt="o", markersize=9 if is_default else 7,
                          color=base_color, markerfacecolor=base_color if is_default else "white",
                          markeredgewidth=2, capsize=4, linewidth=1.2)
            axis.annotate(f"{reward:.1f}", (position, reward + spread), xytext=(0, 4), textcoords="offset points",
                          ha="center", fontsize=8.5)
        axis.set_xticks(positions, labels)
        axis.set_xlim(-0.5, len(labels) - 0.5)
        axis.set_title(title)
        axis.set_ylim(78, 100)
    axes[0].set_ylabel("평가 보상 (평균 ± seed 표준편차)")
    figure.suptitle("Hyperparameter: MaskablePPO + 실드 70% (속이 찬 점 = 기본값, 성공률은 모두 90%)", fontsize=12,
                    fontweight="bold")
    figure.tight_layout()
    save_figure(figure, "05_hyperparameter_lr_gamma.png")


ALGORITHM_HYPERPARAMETERS = [
    ("q_learning", "탐험 기간 (ε 감소 구간)", "", [("epsdecay0.2", "20%"), ("", "50%\n(기본)"), ("epsdecay0.8", "80%")]),
    ("dqn", "target network 갱신 간격", "", [("tui1000", "1,000"), ("tui2500", "2,500"), ("", "10,000\n(기본)")]),
    ("a2c", "n_steps", "", [("", "5\n(기본)"), ("nsteps20", "20"), ("nsteps100", "100")]),
    ("ppo", "entropy 계수", "", [("", "0\n(기본)"), ("ent0.01", "0.01"), ("ent0.05", "0.05")]),
    ("maskable_ppo", "clip range (+실드 70%)", "", [("clip0.1_shield70", "0.1"), ("shield70", "0.2\n(기본)"),
                                                   ("clip0.3_shield70", "0.3")]),
]


def figure_algorithm_hyperparameters():
    figure, axes = plt.subplots(1, 5, figsize=(15, 4))
    for axis, (key, title, _, variants) in zip(axes, ALGORITHM_HYPERPARAMETERS):
        style = ALGORITHM_STYLES[key]
        summaries = [evaluation_summary(key, "4e6", variant) for variant, _ in variants]
        pairs = [(label, summary) for (_, label), summary in zip(variants, summaries) if summary]
        rewards = [summary["reward"] for _, summary in pairs]
        spreads = [summary["spread"] for _, summary in pairs]
        colors = [style["color"] if "기본" in label else style["color"] + "88" for label, _ in pairs]
        bars = axis.bar(range(len(pairs)), rewards, color=colors, width=0.6, edgecolor="white", linewidth=2,
                        yerr=spreads, error_kw={"ecolor": TEXT_SECONDARY, "capsize": 3, "linewidth": 1})
        label_bars(axis, bars, rewards, offsets=spreads)
        axis.set_xticks(range(len(pairs)), [label for label, _ in pairs], fontsize=8)
        axis.set_title(f"{style['label']}\n{title}", fontsize=10)
        axis.set_ylim(0, max(rewards) * 1.35)
    axes[0].set_ylabel("평가 보상")
    figure.suptitle("알고리즘별 핵심 hyperparameter (4 Mbit/s, seed 3개, 진한 막대 = 기본값)", fontsize=12, fontweight="bold")
    figure.tight_layout()
    save_figure(figure, "06_algorithm_hyperparameters.png")


def figure_episode_length():
    figure, (curve_axis, outcome_axis) = plt.subplots(1, 2, figsize=(12, 4.5))
    for key, style in ALGORITHM_STYLES.items():
        runs = [run for run in RUNS.get((key, "4e6", ""), []) if run["train"]]
        if not runs:
            continue
        steps, values = seed_averaged_curve(runs, "length")
        curve_axis.plot(steps, values, color=style["color"], label=style["label"])
    curve_axis.axhline(95, color=TEXT_SECONDARY, linestyle=":", linewidth=1.2)
    curve_axis.annotate("최대 95스텝 (1궤도 완주)", (2000, 95.5), fontsize=8, color=TEXT_SECONDARY, va="bottom")
    curve_axis.set_ylim(0, 100)
    curve_axis.set_xlabel("학습 스텝")
    curve_axis.set_ylabel("에피소드 길이 (스텝, 1스텝 = 1분)")
    curve_axis.set_title("학습 중 에피소드 길이 (짧을수록 일찍 실패)")
    curve_axis.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{int(value / 1000)}k"))
    curve_axis.legend(loc="lower right")

    entries = []
    for key, style in list(ALGORITHM_STYLES.items()) + [("improved_rule", BASELINE_STYLES["improved_rule"])]:
        runs = finished_runs(key)
        if not runs:
            continue
        rows = [row for run in runs for row in run["eval"]]
        failed_lengths = [row["length"] for row in rows if row["success"] == 0]
        entries.append((style["label"], statistics.mean(row["length"] for row in rows),
                        statistics.median(failed_lengths) if failed_lengths else 0, len(failed_lengths), len(rows)))
    positions = np.arange(len(entries))
    bars = outcome_axis.bar(positions, [entry[1] for entry in entries],
                            color=[ALGORITHM_STYLES.get(key, BASELINE_STYLES.get(key))["color"]
                                   for key in list(ALGORITHM_STYLES) + ["improved_rule"]
                                   if finished_runs(key)], width=0.65, edgecolor="white", linewidth=2)
    for bar, entry in zip(bars, entries):
        outcome_axis.annotate(f"평균 {entry[1]:.0f}\n실패 {entry[3]}/{entry[4]}\n실패 시점 {entry[2]:.0f}분",
                              (bar.get_x() + bar.get_width() / 2, bar.get_height()), xytext=(0, 3),
                              textcoords="offset points", ha="center", va="bottom", fontsize=7)
    outcome_axis.set_xticks(positions, [entry[0] for entry in entries], rotation=20)
    outcome_axis.set_ylim(0, 125)
    outcome_axis.set_ylabel("평가 에피소드 평균 길이 (스텝)")
    outcome_axis.set_title("평가 에피소드 길이 (4 Mbit/s, 실패 시점 = 실패한 에피소드의 중앙값)")
    figure.tight_layout()
    save_figure(figure, "07_episode_length.png")


if __name__ == "__main__":
    figure_learning_curves()
    figure_algorithm_comparison()
    figure_bandwidth()
    figure_success_improvement()
    figure_lr_gamma()
    figure_algorithm_hyperparameters()
    figure_episode_length()
