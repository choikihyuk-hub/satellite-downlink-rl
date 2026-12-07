#!/bin/bash
# 첫 학습: 기본 대역폭(4e6 bit/s)에서 PPO, DQN을 seed 3개씩 병렬로 학습 + baseline 평가.
# WSL에서 실행:  bash run_first_batch.sh
source ~/venvs/bsk/bin/activate
cd "$(dirname "$0")"
mkdir -p ../results/logs

TIMESTEPS=100000
BAUD_RATE=4e6

python evaluate_baselines.py --baud-rate $BAUD_RATE --episodes 20 \
  > ../results/logs/baselines_baud${BAUD_RATE}.log 2>&1 &

for algo in ppo dqn; do
  for seed in 0 1 2; do
    python train.py --algo $algo --seed $seed --timesteps $TIMESTEPS --baud-rate $BAUD_RATE \
      > ../results/logs/${algo}_baud${BAUD_RATE}_seed${seed}.log 2>&1 &
  done
done

wait
echo "first batch finished at $(date)"
grep -h "done" ../results/logs/*.log
