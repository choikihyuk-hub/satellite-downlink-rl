#!/bin/bash
# 안전 실드의 휠 기준을 80% → 70%로 낮춘 MaskablePPO (4 Mbit/s, seed 3개). 규칙 기반과 같은 기준.
# WSL에서 실행:  bash run_shield70.sh
source ~/venvs/bsk/bin/activate
cd "$(dirname "$0")"
LOG_DIRECTORY=../results_v2/logs
mkdir -p "$LOG_DIRECTORY"
for seed in 0 1 2; do
  python train.py --algo maskable_ppo --seed ${seed} --timesteps 100000 --shield --shield-wheel-threshold 0.7 \
    > "${LOG_DIRECTORY}/maskable_ppo_baud4e6_seed${seed}_shield70.log" 2>&1 &
  sleep 2
done
wait
echo "$(date) shield70 finished"
grep -h "done" "${LOG_DIRECTORY}"/*shield70.log
