#!/usr/bin/env bash
# Reproduces results/main_100k (logs in logs/, figures in figures/main_100k)
set -e
R=results/main_100k
python -u train.py --algo dqn  --seeds 0 1 2 3 4 --workers 5 --steps 100000 --out-dir $R > logs/main_100k_dqn.log 2>&1 &
python -u train.py --algo sasr --seeds 0 1 2 3 4 --workers 5 --steps 100000 --out-dir $R > logs/main_100k_sasr.log 2>&1 &
wait
python -u train.py --algo sasr --r-min 0 --r-max 1 --tag sasr_pos --seeds 0 1 2 3 4 --workers 5 --steps 100000 --out-dir $R > logs/main_100k_sasr_pos.log 2>&1
python plot.py --runs dqn sasr sasr_pos --results $R --out figures/main_100k | tee logs/main_100k_summary.txt
