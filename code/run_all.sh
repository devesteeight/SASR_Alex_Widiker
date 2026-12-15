#!/usr/bin/env bash
# Reproduces everything shown on the slides, in order (several hours on a laptop CPU):
# all training runs (10 seeds each), statistics, slide figures and the demo data.
set -e
cd "$(dirname "$0")"
mkdir -p logs

bash run_main.sh            # DQN, DQN+SASR, DQN+SASR f in [0,1]   (seeds 0-4)
bash run_main_seeds5-9.sh   # the same for seeds 5-9
bash run_control.sh         # constant penalty -0.3 / -0.6
bash run_ablation.sh        # SASR without Beta sampling, lambda 0.2 / 1.0

# statistics -> logs/stats_*.txt
python stats.py --ref results/main_100k:sasr:"SASR [-1,0]" \
  --runs results/main_100k:dqn:DQN results/control_100k:penalty_0.3:"const -0.3" \
         results/control_100k:penalty_0.6:"const -0.6" results/main_100k:sasr_pos:"SASR [0,1]" \
  | tee logs/stats_main_control.txt
python stats.py --ref results/main_100k:sasr:"SASR (Beta)" \
  --runs results/ablation_100k:sasr_nobeta:"SASR w/o Beta" results/main_100k:dqn:DQN \
  | tee logs/stats_beta_ablation.txt
python stats.py --ref results/main_100k:sasr:"lambda=0.6" \
  --runs results/main_100k:dqn:"lambda=0 (DQN)" results/ablation_100k:sasr_lam0.2:"lambda=0.2" \
         results/ablation_100k:sasr_lam1.0:"lambda=1.0" \
  | tee logs/stats_lambda.txt

# demo data and slide figures
python -u record_trajectories.py --seed 0 --steps 50000 > logs/record_trajectories_seed0.log 2>&1
python presentation/make_figures.py
python presentation/make_figures_v2.py
