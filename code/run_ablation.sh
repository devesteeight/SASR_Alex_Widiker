#!/usr/bin/env bash
# Ablations (10 seeds, 100k steps, otherwise defaults):
#   sasr_nobeta : SASR without Beta sampling, r = N_S/(N_S+N_F)   (paper Fig. 6a)
#   sasr_lam0.2 / sasr_lam1.0 : shaped reward weight lambda        (paper Fig. 6e; lambda=0.6 is results/main_100k/sasr)
# Results: results/ablation_100k/  Logs: logs/ablation_100k_*
set -e
R=results/ablation_100k
S="0 1 2 3 4 5 6 7 8 9"
python -u train.py --algo sasr --no-beta-sampling --tag sasr_nobeta --seeds $S --workers 3 --out-dir $R > logs/ablation_100k_sasr_nobeta.log 2>&1 &
python -u train.py --algo sasr --lam 0.2 --tag sasr_lam0.2 --seeds $S --workers 3 --out-dir $R > logs/ablation_100k_sasr_lam0.2.log 2>&1 &
python -u train.py --algo sasr --lam 1.0 --tag sasr_lam1.0 --seeds $S --workers 2 --out-dir $R > logs/ablation_100k_sasr_lam1.0.log 2>&1 &
wait
python plot_compare.py --out figures/ablation_100k \
  --runs results/main_100k:dqn:"DQN" results/main_100k:sasr:"SASR (Beta sampling)" $R:sasr_nobeta:"SASR w/o Beta sampling" \
  | tee logs/ablation_100k_beta_summary.txt
python plot_compare.py --out figures/ablation_100k_lambda \
  --runs results/main_100k:dqn:"lambda=0 (DQN)" $R:sasr_lam0.2:"lambda=0.2" results/main_100k:sasr:"lambda=0.6" $R:sasr_lam1.0:"lambda=1.0" \
  | tee logs/ablation_100k_lambda_summary.txt
