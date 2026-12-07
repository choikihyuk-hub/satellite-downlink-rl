#!/bin/bash
# 알고리즘 5개를 아주 짧게 돌려서 학습·저장·평가·불러오기가 모두 되는지 확인한다.
source ~/venvs/bsk/bin/activate
cd "$(dirname "$0")"
for algo in ppo dqn a2c maskable_ppo; do
  python train.py --algo $algo --timesteps 300 --checkpoint-every 200 --eval-episodes 1 --tag smoke 2>&1 | grep -v eclipse
  python run_model.py ../results_v2/${algo}_baud4e6_seed0_smoke/model.zip --episodes 1 2>&1 | grep -v eclipse | tail -1
done
python q_learning.py --timesteps 300 --checkpoint-every 200 --eval-episodes 1 2>&1 | grep -v eclipse
python run_model.py ../results_v2/q_learning_baud4e6_seed0/q_table.npy --episodes 1 2>&1 | grep -v eclipse | tail -1
ls ../results_v2
