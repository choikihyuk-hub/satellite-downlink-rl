#!/bin/bash
# Hyperparameter 실험: 가장 좋은 설정(MaskablePPO + 실드 70%, 4 Mbit/s)에서
#   learning rate 1e-4, 1e-3 (기본 3e-4)  /  gamma 0.95, 0.999 (기본 0.99)
# 를 하나씩 바꿔 본다. 각 seed 3개 = 12회. 기본값 결과는 *_shield70 실행을 그대로 쓴다.
# WSL에서 실행:  bash run_hyperparameter_queue.sh
source ~/venvs/bsk/bin/activate
cd "$(dirname "$0")"
LOG_DIRECTORY=../results_v2/logs
mkdir -p "$LOG_DIRECTORY"
MAX_PARALLEL=${MAX_PARALLEL:-5}
COMMON_ARGUMENTS="--algo maskable_ppo --timesteps 100000 --shield --shield-wheel-threshold 0.7"
RESULTS_DIRECTORY=../results_v2

# 형식: "로그 이름|결과 폴더 이름|명령". 평가까지 끝난 실험(eval_episodes.csv가 있음)은 건너뛴다.
JOBS=()
for seed in 0 1 2; do
  JOBS+=("lr1e-4_seed${seed}|maskable_ppo_baud4e6_seed${seed}_lr1e-04_shield70|python train.py ${COMMON_ARGUMENTS} --seed ${seed} --learning-rate 1e-4")
  JOBS+=("lr1e-3_seed${seed}|maskable_ppo_baud4e6_seed${seed}_lr1e-03_shield70|python train.py ${COMMON_ARGUMENTS} --seed ${seed} --learning-rate 1e-3")
  JOBS+=("gamma0.95_seed${seed}|maskable_ppo_baud4e6_seed${seed}_gamma0.95_shield70|python train.py ${COMMON_ARGUMENTS} --seed ${seed} --gamma 0.95")
  JOBS+=("gamma0.999_seed${seed}|maskable_ppo_baud4e6_seed${seed}_gamma0.999_shield70|python train.py ${COMMON_ARGUMENTS} --seed ${seed} --gamma 0.999")
done

echo "$(date) queue start: ${#JOBS[@]} jobs"
for job in "${JOBS[@]}"; do
  IFS="|" read -r job_name run_name job_command <<< "$job"
  if [ -f "${RESULTS_DIRECTORY}/${run_name}/eval_episodes.csv" ]; then
    echo "skip ${job_name} (already finished)"
    continue
  fi
  while [ "$(pgrep -c -P $$)" -ge "$MAX_PARALLEL" ]; do
    sleep 30
  done
  echo "$(date) start ${job_name}"
  $job_command > "${LOG_DIRECTORY}/hyperparameter_${job_name}.log" 2>&1 &
  sleep 2
done
wait
echo "$(date) queue finished"
grep -h "done" "${LOG_DIRECTORY}"/hyperparameter_*.log
