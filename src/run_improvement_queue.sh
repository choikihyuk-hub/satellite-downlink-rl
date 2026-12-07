#!/bin/bash
# 성공률·보상 추가 개선 실험 (MaskablePPO, 4 Mbit/s, seed 3개씩 = 9회)
#   A   : 개선 실드 (휠 > 70%면 Desat 또는 Charge 허용)                 10만 스텝
#   A+B : 개선 실드 + 좋은 hyperparameter 조합 (lr 1e-3, γ 0.95, clip 0.1, entropy 0.01)  10만 스텝
#   A+B : 위와 같고 30만 스텝 (최종 모델 후보)
# 평가까지 끝난 실험은 건너뛴다.
# WSL에서 실행:  MAX_PARALLEL=9 bash run_improvement_queue.sh
source ~/venvs/bsk/bin/activate
cd "$(dirname "$0")"
LOG_DIRECTORY=../results_v2/logs
RESULTS_DIRECTORY=../results_v2
mkdir -p "$LOG_DIRECTORY"
MAX_PARALLEL=${MAX_PARALLEL:-9}
SHIELD="--algo maskable_ppo --shield --shield-wheel-threshold 0.7 --shield-allow-charge"
BEST="--learning-rate 1e-3 --gamma 0.95 --clip-range 0.1 --ent-coef 0.01"

# 형식: "결과 폴더 이름|명령" (30만 스텝짜리를 먼저 띄워서 오래 걸리는 것부터 시작)
JOBS=()
for seed in 0 1 2; do
  JOBS+=("maskable_ppo_baud4e6_seed${seed}_lr1e-03_gamma0.95_ent0.01_clip0.1_shield70dc_300k|python train.py ${SHIELD} ${BEST} --seed ${seed} --timesteps 300000 --tag 300k")
done
for seed in 0 1 2; do
  JOBS+=("maskable_ppo_baud4e6_seed${seed}_shield70dc|python train.py ${SHIELD} --seed ${seed} --timesteps 100000")
  JOBS+=("maskable_ppo_baud4e6_seed${seed}_lr1e-03_gamma0.95_ent0.01_clip0.1_shield70dc|python train.py ${SHIELD} ${BEST} --seed ${seed} --timesteps 100000")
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
grep -h "evaluation done" "${LOG_DIRECTORY}"/*shield70dc*.log | wc -l
