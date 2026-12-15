#!/usr/bin/env bash
# Adds seeds 5-9 to results/main_100k (same settings as run_main.sh), then re-plots all 10 seeds.
set -e
R=results/main_100k
python -u train.py --algo dqn  --seeds 5 6 7 8 9 --workers 5 --steps 100000 --out-dir $R > logs/main_100k_dqn_seeds5-9.log 2>&1 &
python -u train.py --algo sasr --seeds 5 6 7 8 9 --workers 5 --steps 100000 --out-dir $R > logs/main_100k_sasr_seeds5-9.log 2>&1 &
wait
python -u train.py --algo sasr --r-min 0 --r-max 1 --tag sasr_pos --seeds 5 6 7 8 9 --workers 5 --steps 100000 --out-dir $R > logs/main_100k_sasr_pos_seeds5-9.log 2>&1
mv logs/main_100k_summary.txt logs/main_100k_summary_seeds0-4.txt
mkdir -p figures/main_100k_seeds0-4 && mv figures/main_100k/*.png figures/main_100k_seeds0-4/
python plot.py --runs dqn sasr sasr_pos --results $R --out figures/main_100k | tee logs/main_100k_summary.txt
