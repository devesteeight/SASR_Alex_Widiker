"""Plot runs from DIFFERENT results folders together (e.g. main experiment + control).

Each run is given as  <results_dir>:<run>[:<label>]

  python plot_compare.py --out figures/compare_100k \
      --runs results/main_100k:dqn:DQN \
             results/main_100k:sasr:"DQN+SASR [-1,0]" \
             results/control_100k:penalty_0.3:"DQN+const -0.3" \
             results/control_100k:penalty_0.6:"DQN+const -0.6"

Writes learning_curves.png and state_visitation.png and prints the summary table (same as plot.py).
"""
from __future__ import annotations

import argparse
import os

from plot import load, plot_curves, plot_visitation, summary

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help="<results_dir>:<run>[:<label>]")
    p.add_argument("--out", default="figures/compare")
    p.add_argument("--bin", type=int, default=2000)
    p.add_argument("--seed-idx", type=int, default=0)
    a = p.parse_args()

    data = {}
    for spec in a.runs:
        parts = spec.split(":")
        # allow Windows drive letters like C:/... in the directory part
        if len(parts) >= 2 and len(parts[0]) == 1 and parts[1].startswith(("/", "\\")):
            parts = [parts[0] + ":" + parts[1]] + parts[2:]
        results_dir, run = parts[0], parts[1]
        label = parts[2] if len(parts) > 2 else run
        data[label] = load(results_dir, run)

    os.makedirs(a.out, exist_ok=True)
    plot_curves(data, a.out, a.bin)
    plot_visitation(data, a.out, a.seed_idx)
    summary(data)
    print(f"figures written to {a.out}/")
