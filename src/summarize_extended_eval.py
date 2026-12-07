"""results_v2/extended_eval/의 추가 평가 결과를 정책별로 묶어 마크다운 표로 출력한다.

실행: python summarize_extended_eval.py
"""

import csv
import os
import re
import statistics
from collections import defaultdict

from train import RESULTS_ROOT

EXTENDED_EVAL_DIRECTORY = os.path.abspath(os.path.join(RESULTS_ROOT, "extended_eval"))
FILE_PATTERN = re.compile(r"^(?P<policy>.+?)(?:_seed(?P<seed>\d+)(?P<variant>_.+?)?)?_orbits(?P<orbits>\d+)_episodes(?P<episodes>\d+)\.csv$")

DISPLAY_NAMES = {
    ("random", ""): "Random",
    ("simple_rule", ""): "단순 규칙",
    ("improved_rule", ""): "개선 규칙",
    ("q_learning_baud4e6", ""): "Q-learning",
    ("dqn_baud4e6", ""): "DQN",
    ("a2c_baud4e6", ""): "A2C",
    ("ppo_baud4e6", ""): "PPO",
    ("maskable_ppo_baud4e6", ""): "MaskablePPO",
    ("maskable_ppo_baud4e6", "_shield70"): "MaskablePPO + 실드 70%",
    ("maskable_ppo_baud4e6", "_lr1e-03_gamma0.95_ent0.01_clip0.1_shield70dc_300k"): "최종 모델 (개선 실드 + 최적 조합, 30만 step)",
}


def read_rows(csv_path: str) -> list[dict]:
    with open(csv_path, newline="") as csv_file:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(csv_file)]


def main() -> None:
    groups = defaultdict(list)
    for file_name in sorted(os.listdir(EXTENDED_EVAL_DIRECTORY)):
        match = FILE_PATTERN.match(file_name)
        if not match:
            continue
        key = (match["policy"], match["variant"] or "", int(match["orbits"]), int(match["episodes"]))
        groups[key].append(read_rows(os.path.join(EXTENDED_EVAL_DIRECTORY, file_name)))

    for orbits in sorted({key[2] for key in groups}):
        print(f"\n### {orbits}궤도 평가\n")
        print("| 정책 | 에피소드 × seed | 평균 보상 | ± seed 표준편차 | 성공률 | 배터리 방전 | 휠 포화 |")
        print("|------|------|------|------|------|------|------|")
        rows = []
        for (policy, variant, group_orbits, episodes), seed_runs in groups.items():
            if group_orbits != orbits:
                continue
            seed_means = [statistics.mean(row["reward"] for row in run) for run in seed_runs]
            all_rows = [row for run in seed_runs for row in run]
            rows.append((
                statistics.mean(seed_means),
                DISPLAY_NAMES.get((policy, variant), policy + variant),
                f"{episodes} × {len(seed_runs)}",
                statistics.stdev(seed_means) if len(seed_means) > 1 else None,
                statistics.mean(row["success"] for row in all_rows),
                sum(row["failure_cause"] == 1 for row in all_rows),
                sum(row["failure_cause"] == 2 for row in all_rows),
                len(all_rows),
            ))
        for reward, name, count, spread, success, battery, wheel, total in sorted(rows, reverse=True):
            spread_text = f"± {spread:.1f}" if spread is not None else "—"
            print(f"| {name} | {count} | {reward:.1f} | {spread_text} | {success:.0%} | {battery} / {total} | {wheel} / {total} |")


if __name__ == "__main__":
    main()
