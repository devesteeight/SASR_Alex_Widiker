#!/usr/bin/env bash
# Control experiment: constant per-step penalty instead of SASR (10 seeds, 100k steps).
# Results: results/control_100k/  Logs: logs/control_100k_*  Figures: figures/control_100k/, figures/compare_100k/
set -e
R=results/control_100k
mkdir -p logs
python -u train_control.py --penalty -0.3 --seeds 0 1 2 3 4 5 6 7 8 9 --workers 5 --out-dir $R > logs/control_100k_penalty_0.3.log 2>&1 &
python -u train_control.py --penalty -0.6 --seeds 0 1 2 3 4 5 6 7 8 9 --workers 5 --out-dir $R > logs/control_100k_penalty_0.6.log 2>&1 &
wait
python plot_compare.py --out figures/control_100k \
  --runs $R:penalty_0.3:"const -0.3" $R:penalty_0.6:"const -0.6" | tee logs/control_100k_summary.txt
python plot_compare.py --out figures/compare_100k \
  --runs results/main_100k:dqn:"DQN" results/main_100k:sasr:"DQN+SASR [-1,0]" \
         $R:penalty_0.3:"DQN+const -0.3" $R:penalty_0.6:"DQN+const -0.6" \
         results/main_100k:sasr_pos:"DQN+SASR [0,1]" | tee logs/compare_100k_summary.txt
