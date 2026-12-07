#!/bin/bash
# v2 전체 실험 대기열. 동시에 MAX_PARALLEL개까지만 돌리고, 하나가 끝나면 다음 실험을 시작한다.
#   1단계: 기본 대역폭(4 Mbit/s)에서 알고리즘 5개 × seed 3개 = 15회
#   2단계: 대역폭 2·1 Mbit/s에서 PPO, MaskablePPO, DQN × seed 3개 = 18회
# 각 대역폭의 baseline(Random, 규칙 2종) 평가는 맨 앞에서 먼저 한다.
# WSL에서 실행:  bash run_v2_queue.sh
source ~/venvs/bsk/bin/activate
cd "$(dirname "$0")"
LOG_DIRECTORY=../results_v2/logs
mkdir -p "$LOG_DIRECTORY"
MAX_PARALLEL=5  # 프로세스당 약 300~450MB. WSL 메모리 7.2GB 중 VS Code 서버가 약 1.7GB를 쓴다
TIMESTEPS=100000

JOBS=()
for baud_rate in 4e6 2e6 1e6; do
  JOBS+=("baselines_baud${baud_rate}|python evaluate_baselines.py --baud-rate ${baud_rate} --episodes 20")
done
for seed in 0 1 2; do
  for algo in ppo dqn a2c maskable_ppo; do
    JOBS+=("${algo}_baud4e6_seed${seed}|python train.py --algo ${algo} --seed ${seed} --timesteps ${TIMESTEPS} --baud-rate 4e6")
  done
  JOBS+=("q_learning_baud4e6_seed${seed}|python q_learning.py --seed ${seed} --timesteps ${TIMESTEPS} --baud-rate 4e6")
done
for baud_rate in 2e6 1e6; do
  for seed in 0 1 2; do
    for algo in ppo maskable_ppo dqn; do
      JOBS+=("${algo}_baud${baud_rate}_seed${seed}|python train.py --algo ${algo} --seed ${seed} --timesteps ${TIMESTEPS} --baud-rate ${baud_rate}")
    done
  done
done

echo "$(date) queue start: ${#JOBS[@]} jobs"
for job in "${JOBS[@]}"; do
  job_name="${job%%|*}"
  job_command="${job#*|}"
  # 이 스크립트가 띄운 자식 프로세스 수를 OS에 직접 묻는다 (jobs를 파이프 안에서 쓰면 항상 0이 나온다)
  while [ "$(pgrep -c -P $$)" -ge "$MAX_PARALLEL" ]; do
    sleep 30
  done
  echo "$(date) start ${job_name}"
  $job_command > "${LOG_DIRECTORY}/${job_name}.log" 2>&1 &
  sleep 2
done
wait
echo "$(date) queue finished"
grep -h "done" "${LOG_DIRECTORY}"/*.log
