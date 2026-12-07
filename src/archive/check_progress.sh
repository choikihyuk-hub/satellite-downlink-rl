#!/bin/bash
# 학습 진행 상황 확인:  bash check_progress.sh
cd "$(dirname "$0")/../results" || exit 1
echo "running processes: $(ps aux | grep -E 'train.py|evaluate_baselines' | grep -v grep | wc -l)"
free -h | head -2
printf "%-32s %8s %10s %12s\n" run episodes steps last10_reward
for csv_path in */train_episodes.csv; do
  [ -f "$csv_path" ] || continue
  run_name=$(dirname "$csv_path")
  episode_count=$(($(wc -l < "$csv_path") - 1))
  last_steps=$(tail -n 1 "$csv_path" | cut -d, -f2)
  last10_reward=$(tail -n 10 "$csv_path" | awk -F, 'NR>0 && $1!="episode" {sum+=$3; n++} END {if (n>0) printf "%.1f", sum/n}')
  printf "%-32s %8s %10s %12s\n" "$run_name" "$episode_count" "$last_steps" "$last10_reward"
done
for csv_path in */eval_episodes.csv; do
  [ -f "$csv_path" ] || continue
  mean_reward=$(awk -F, 'NR>1 {sum+=$3; success+=$5; n++} END {if (n>0) printf "reward=%.1f success=%.2f n=%d", sum/n, success/n, n}' "$csv_path")
  echo "EVAL $(dirname "$csv_path"): $mean_reward"
done
