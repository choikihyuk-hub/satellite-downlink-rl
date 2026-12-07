#!/bin/bash
# 알고리즘별 핵심 hyperparameter 실험 (4 Mbit/s, 값 2개 × seed 3개 = 알고리즘당 6회, 총 30회).
#   Q-learning   : 탐험 기간 (epsilon decay fraction)   0.2, 0.8   (기본 0.5)
#   DQN          : target network 갱신 간격              1000, 2500 (기본 10000)
#   A2C          : n_steps                               20, 100    (기본 5)
#   PPO          : entropy 계수                          0.01, 0.05 (기본 0)
#   MaskablePPO  : clip range (+ 실드 70%)               0.1, 0.3   (기본 0.2)
# 기본값 결과는 이미 있는 실험을 그대로 쓴다. 평가까지 끝난 실험은 건너뛴다.
# WSL에서 실행:  MAX_PARALLEL=8 bash run_algorithm_hyperparameter_queue.sh
source ~/venvs/bsk/bin/activate
cd "$(dirname "$0")"
LOG_DIRECTORY=../results_v2/logs
RESULTS_DIRECTORY=../results_v2
mkdir -p "$LOG_DIRECTORY"
MAX_PARALLEL=${MAX_PARALLEL:-8}
TRAIN="python train.py --timesteps 100000"
SHIELD70="--shield --shield-wheel-threshold 0.7"

# 형식: "결과 폴더 이름|명령"
JOBS=()
for seed in 0 1 2; do
  JOBS+=("dqn_baud4e6_seed${seed}_tui1000|${TRAIN} --algo dqn --seed ${seed} --target-update-interval 1000")
  JOBS+=("dqn_baud4e6_seed${seed}_tui2500|${TRAIN} --algo dqn --seed ${seed} --target-update-interval 2500")
  JOBS+=("a2c_baud4e6_seed${seed}_nsteps20|${TRAIN} --algo a2c --seed ${seed} --n-steps 20")
  JOBS+=("a2c_baud4e6_seed${seed}_nsteps100|${TRAIN} --algo a2c --seed ${seed} --n-steps 100")
  JOBS+=("ppo_baud4e6_seed${seed}_ent0.01|${TRAIN} --algo ppo --seed ${seed} --ent-coef 0.01")
  JOBS+=("ppo_baud4e6_seed${seed}_ent0.05|${TRAIN} --algo ppo --seed ${seed} --ent-coef 0.05")
  JOBS+=("maskable_ppo_baud4e6_seed${seed}_clip0.1_shield70|${TRAIN} --algo maskable_ppo --seed ${seed} --clip-range 0.1 ${SHIELD70}")
  JOBS+=("maskable_ppo_baud4e6_seed${seed}_clip0.3_shield70|${TRAIN} --algo maskable_ppo --seed ${seed} --clip-range 0.3 ${SHIELD70}")
  JOBS+=("q_learning_baud4e6_seed${seed}_epsdecay0.2|python q_learning.py --timesteps 100000 --seed ${seed} --epsilon-decay-fraction 0.2")
  JOBS+=("q_learning_baud4e6_seed${seed}_epsdecay0.8|python q_learning.py --timesteps 100000 --seed ${seed} --epsilon-decay-fraction 0.8")
done

echo "$(date) queue start: ${#JOBS[@]} jobs"
for job in "${JOBS[@]}"; do
  IFS="|" read -r run_name job_command <<< "$job"
  if [ -f "${RESULTS_DIRECTORY}/${run_name}/eval_episodes.csv" ]; then
    echo "skip ${run_name} (already finished)"
    continue
  fi
  while [ "$(pgrep -c -P $$)" -ge "$MAX_PARALLEL" ]; do
    sleep 30
  done
  echo "$(date) start ${run_name}"
  $job_command > "${LOG_DIRECTORY}/${run_name}.log" 2>&1 &
  sleep 2
done
wait
echo "$(date) queue finished"
grep -h "evaluation done" "${LOG_DIRECTORY}"/*_tui*.log "${LOG_DIRECTORY}"/*_nsteps*.log "${LOG_DIRECTORY}"/*_ent0*.log "${LOG_DIRECTORY}"/*_clip0*.log "${LOG_DIRECTORY}"/*_epsdecay*.log | wc -l
