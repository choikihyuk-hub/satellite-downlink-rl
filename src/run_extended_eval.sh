#!/bin/bash
# 추가 평가 (학습 없음):
#   1) 1궤도 100 에피소드: 비교 기준 3개 + 알고리즘 5개(seed 3) + 실드 70% + 최종 조합 30만 스텝
#   2) 3궤도 20 에피소드: 개선 규칙, MaskablePPO 기본·실드 70%·최종 조합 (1궤도로 학습한 모델의 일반화)
# WSL에서 실행:  bash run_extended_eval.sh
source ~/venvs/bsk/bin/activate
cd "$(dirname "$0")"
LOG_DIRECTORY=../results_v2/logs
mkdir -p "$LOG_DIRECTORY"
MAX_PARALLEL=${MAX_PARALLEL:-8}

FINAL=lr1e-03_gamma0.95_ent0.01_clip0.1_shield70dc_300k
JOBS=()
for baseline in random simple_rule improved_rule; do
  JOBS+=("--policy ${baseline} --episodes 100 --orbits 1")
done
for seed in 0 1 2; do
  for algo in q_learning dqn a2c ppo maskable_ppo; do
    JOBS+=("--policy ${algo}_baud4e6_seed${seed} --episodes 100 --orbits 1")
  done
  JOBS+=("--policy maskable_ppo_baud4e6_seed${seed}_shield70 --episodes 100 --orbits 1")
  JOBS+=("--policy maskable_ppo_baud4e6_seed${seed}_${FINAL} --episodes 100 --orbits 1")
done
JOBS+=("--policy improved_rule --episodes 20 --orbits 3")
for seed in 0 1 2; do
  for variant in "" "_shield70" "_${FINAL}"; do
    JOBS+=("--policy maskable_ppo_baud4e6_seed${seed}${variant} --episodes 20 --orbits 3")
  done
done

echo "$(date) extended eval start: ${#JOBS[@]} jobs"
for job_arguments in "${JOBS[@]}"; do
  while [ "$(pgrep -c -P $$)" -ge "$MAX_PARALLEL" ]; do
    sleep 10
  done
  python evaluate_extended.py ${job_arguments} >> "${LOG_DIRECTORY}/extended_eval.log" 2>&1 &
  sleep 1
done
wait
echo "$(date) extended eval finished"
grep -c "done ->" "${LOG_DIRECTORY}/extended_eval.log"
grep -iE "Traceback|Error" "${LOG_DIRECTORY}/extended_eval.log" | head -5
