"""Record every trajectory (normalised states + success flag) of one DQN+SASR training run.

The demo's "Mechanism" tab rebuilds SASR's success/failure estimates from these trajectories
live, with whatever retention rate / bandwidth / lambda is set on the sliders.

  python record_trajectories.py --seed 0 --steps 50000      # -> demo_data/trajectories_seed0.npz
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch

import train as train_mod
from sasr import SASR
from train import Config


class RecordingSASR(SASR):
    """Normal SASR that also remembers every trajectory it is given (before retention)."""
    episodes: list = []

    def add_trajectory(self, states, success):
        RecordingSASR.episodes.append((np.asarray(states, dtype=np.float32), bool(success)))
        super().add_trajectory(states, success)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=50_000)
    p.add_argument("--out", default="demo_data")
    a = p.parse_args()

    torch.set_num_threads(1)
    train_mod.SASR = RecordingSASR
    cfg = Config(algo="sasr", seed=a.seed, total_steps=a.steps, tag="record", out_dir=a.out)
    log = train_mod.train(cfg)

    eps = RecordingSASR.episodes
    lengths = np.array([len(s) for s, _ in eps])
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"trajectories_seed{a.seed}.npz")
    np.savez_compressed(path, states=np.concatenate([s for s, _ in eps]),
                        lengths=lengths, success=np.array([f for _, f in eps]),
                        end_step=np.cumsum(lengths))
    print(f"saved {path}: {len(eps)} episodes, {int(np.sum([f for _, f in eps]))} successful, "
          f"{lengths.sum()} states")
