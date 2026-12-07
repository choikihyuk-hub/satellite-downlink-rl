#!/bin/bash
# 성공률 개선 실험 (4 Mbit/s): 실패 벌점 강화(-100)와 안전 실드.
#   MaskablePPO + 벌점 -100, MaskablePPO + 실드, PPO + 벌점 -100  (각 seed 3개 = 9회)
# 평가는 기존 결과와 비교할 수 있게 항상 벌점 -10으로 한다.
# WSL에서 실행:  bash run_safety_queue.sh
source ~/venvs/bsk/bin/activate
cd "$(dirname "$0")"
LOG_DIRECTORY=../results_v2/logs
mkdir -p "$LOG_DIRECTORY"
MAX_PARALLEL=5
TIMESTEPS=100000

JOBS=()
for seed in 0 1 2; do
  JOBS+=("maskable_ppo_baud4e6_seed${seed}_fp100|python train.py --algo maskable_ppo --seed ${seed} --timesteps ${TIMESTEPS} --failure-penalty -100")
  JOBS+=("maskable_ppo_baud4e6_seed${seed}_shield|python train.py --algo maskable_ppo --seed ${seed} --timesteps ${TIMESTEPS} --shield")
  JOBS+=("ppo_baud4e6_seed${seed}_fp100|python train.py --algo ppo --seed ${seed} --timesteps ${TIMESTEPS} --failure-penalty -100")
done

echo "$(date) queue start: ${#JOBS[@]} jobs"
for job in "${JOBS[@]}"; do
  job_name="${job%%|*}"
  job_command="${job#*|}"
  while [ "$(pgrep -c -P $$)" -ge "$MAX_PARALLEL" ]; do
    sleep 30
  done
  echo "$(date) start ${job_name}"
  $job_command > "${LOG_DIRECTORY}/${job_name}.log" 2>&1 &
  sleep 2
done
wait
echo "$(date) queue finished"
grep -h "done" "${LOG_DIRECTORY}"/*fp100.log "${LOG_DIRECTORY}"/*shield.log
