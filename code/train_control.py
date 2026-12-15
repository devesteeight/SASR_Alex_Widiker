"""Control experiment: is it SASR's Beta estimate that helps, or just the per-step penalty?

With the default shaping range f in [-1, 0], SASR adds a NEGATIVE reward every step. That alone
can speed up learning in MountainCar: the episode ends at the goal, and the Q-values become
negative, which makes untried actions look better than tried ones (optimistic initialisation).
This script replaces the SASR bonus with a CONSTANT per-step penalty and keeps everything else
identical:
  * the training loop is train.train() from train.py, unchanged
  * the same DQN, hyperparameters, seeds, step budget, sparse env reward, evaluation and logging
  * no success/failure buffers, no KDE/RFF, no Beta sampling

Reference values: SASR's bonus is lam * (f(r)) with f in [-1, 0], lam = 0.6, so it lies in
[-0.6, 0]. Early in training almost all episodes fail (r ~ 0 -> bonus ~ -0.6). Later it moves
towards 0. We therefore test -0.6 (the early SASR value) and -0.3 (roughly its midpoint).

Examples
--------
  python train_control.py --penalty -0.3 --seeds 0 1 2 3 4 5 6 7 8 9 --workers 5
  python train_control.py --penalty -0.6 --seeds 0 1 2 3 4 5 6 7 8 9 --workers 5

Output: results/control_100k/penalty_<value>/seed<k>.npz (same format as train.py).
Note: config.json shows algo "sasr", because the run uses the SASR branch of train.train() with the
SASR object swapped out. The "extra" field records that it is the constant-penalty control.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from multiprocessing import Pool

import numpy as np
import torch

import train as train_mod
from train import Config


class ConstantShaping:
    """Same interface as sasr.SASR, but the 'shaped reward' is a fixed number per step."""

    def __init__(self, penalty: float):
        self.penalty = float(penalty)
        self.size_S = 0  # no buffers; kept so that train.py's log line still works
        self.size_F = 0

    def add_trajectory(self, states, success):
        pass

    def shaped_reward(self, states, sample=True):
        return np.full(len(np.atleast_2d(states)), self.penalty)

    def grid_stats(self, grid_states):
        n = len(grid_states)
        return {"mean": np.full(n, np.nan), "std": np.full(n, np.nan),
                "n_s": np.zeros(n), "n_f": np.zeros(n)}


def _run_control(cfg: Config) -> str:
    # Swap the SASR class inside train.py for this worker process only (also works with the
    # 'spawn' start method on Windows, because this runs inside the worker).
    penalty = cfg.extra["penalty"]
    train_mod.SASR = lambda *args, **kwargs: ConstantShaping(penalty)
    torch.set_num_threads(1)
    log = train_mod.train(cfg)
    path = train_mod.save(cfg, log)
    print(f"saved {path}  (final eval success {log['eval_success'][-1]:.2f}, "
          f"{log['runtime_s']:.0f}s)", flush=True)
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--penalty", type=float, required=True, help="constant reward added every step, e.g. -0.3")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--steps", type=int, default=Config.total_steps)
    p.add_argument("--tag", default="", help="default: penalty_<abs value>")
    p.add_argument("--out-dir", default="results/control_100k")
    a = p.parse_args()

    tag = a.tag or f"penalty_{abs(a.penalty):g}"
    base = Config(algo="sasr", total_steps=a.steps, tag=tag, out_dir=a.out_dir,
                  extra={"control": "constant_penalty", "penalty": a.penalty})
    cfgs = [Config(**{**asdict(base), "seed": s}) for s in a.seeds]
    if a.workers > 1:
        with Pool(a.workers) as pool:
            pool.map(_run_control, cfgs)
    else:
        for c in cfgs:
            _run_control(c)
