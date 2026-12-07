#!/bin/bash
# 메모리 부족으로 멈춘 seed 2 학습을, 동시에 도는 학습이 4개 미만이 될 때마다 하나씩 시작한다.
source ~/venvs/bsk/bin/activate
cd "$(dirname "$0")"
MAX_PARALLEL=4

count_running() {
  ps aux | grep "[t]rain.py" | wc -l
}

for algo in ppo dqn; do
  while [ "$(count_running)" -ge "$MAX_PARALLEL" ]; do
    sleep 60
  done
  echo "$(date) start $algo seed 2"
  python train.py --algo $algo --seed 2 --timesteps 100000 --baud-rate 4e6 \
    > ../results/logs/${algo}_baud4e6_seed2.log 2>&1 &
  sleep 5
done
wait
echo "seed 2 runs finished at $(date)"
grep -h "done" ../results/logs/*seed2.log
