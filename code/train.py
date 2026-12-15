"""Train DQN or DQN+SASR on a sparse-reward MountainCar and save logs.

Examples
--------
  python train.py --algo dqn  --seeds 0 1 2 --steps 100000
  python train.py --algo sasr --seeds 0 1 2 --steps 100000 --lam 0.6
  python train.py --algo sasr --no-beta-sampling --tag sasr_nobeta     # paper ablation
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass, field
from multiprocessing import Pool

import gymnasium as gym
import numpy as np
import torch

from dqn import DQNAgent, ReplayBuffer
from sasr import SASR


@dataclass
class Config:
    algo: str = "sasr"                 # "dqn" | "sasr"
    seed: int = 0
    total_steps: int = 100_000
    max_episode_steps: int = 200       # gymnasium default (paper: 1000)
    reward: str = "sparse"             # "sparse": 1 at goal, else 0 (paper setting) | "original": -1 per step
    # DQN
    lr: float = 1e-3
    gamma: float = 0.99
    hidden: int = 128
    batch_size: int = 128
    buffer_size: int = 100_000
    learning_starts: int = 5_000       # paper: burn-in 5000
    train_freq: int = 1
    target_update: int = 500
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_fraction: float = 0.3          # fraction of total_steps for linear eps decay
    double_dqn: bool = False
    # SASR (defaults = paper Table 12)
    lam: float = 0.6
    bandwidth: float = 0.2             # on states normalised to [-1, 1]
    n_features: int = 1000
    retention: float = 0.1
    # f(x) = r_min + x (r_max - r_min). NOTE: the paper does not report its range. With a
    # POSITIVE range (e.g. [0, 1]) and an episode that TERMINATES at the goal, the agent
    # learns to avoid the goal (it keeps collecting shaping reward). Default is therefore
    # the non-positive range [-1, 0]. Try --r-min 0 --r-max 1 to see the failure mode.
    r_min: float = -1.0
    r_max: float = 0.0
    beta_sampling: bool = True
    # logging
    eval_every: int = 5_000
    eval_episodes: int = 5
    snapshot_every: int = 10_000       # state-visitation + success-rate maps (Fig. 4/5 analogue)
    grid_bins: int = 40
    tag: str = ""
    out_dir: str = "results"
    extra: dict = field(default_factory=dict)

    def run_name(self) -> str:
        return self.tag or self.algo


# --------------------------------------------------------------------------- env
def make_env(cfg: Config) -> gym.Env:
    return gym.make("MountainCar-v0", max_episode_steps=cfg.max_episode_steps)


class Normalizer:
    """Maps (position, velocity) to [-1, 1]^2. Used for the Q-net input AND for SASR's KDE,
    so that one bandwidth h makes sense for both dimensions."""

    def __init__(self, space: gym.spaces.Box):
        self.low, self.high = space.low.astype(np.float32), space.high.astype(np.float32)

    def __call__(self, s):
        return (2.0 * (np.asarray(s, dtype=np.float32) - self.low) / (self.high - self.low) - 1.0)


def env_reward(cfg: Config, r: float, terminated: bool) -> float:
    if cfg.reward == "sparse":
        return 1.0 if terminated else 0.0
    return float(r)


def epsilon(cfg: Config, step: int) -> float:
    frac = min(1.0, step / max(1, cfg.eps_fraction * cfg.total_steps))
    return cfg.eps_start + frac * (cfg.eps_end - cfg.eps_start)


def evaluate(agent: DQNAgent, cfg: Config, norm: Normalizer, seed: int) -> tuple[float, float]:
    env = make_env(cfg)
    succ, lengths = [], []
    rng = np.random.default_rng(seed)
    for ep in range(cfg.eval_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done, n = False, 0
        while not done:
            obs, _, term, trunc, _ = env.step(agent.act(norm(obs), 0.0, rng))
            n += 1
            done = term or trunc
        succ.append(float(term))
        lengths.append(n)
    env.close()
    return float(np.mean(succ)), float(np.mean(lengths))


# --------------------------------------------------------------------------- main loop
def train(cfg: Config, verbose: bool = True) -> dict:
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    env = make_env(cfg)
    norm = Normalizer(env.observation_space)
    state_dim, n_actions = env.observation_space.shape[0], env.action_space.n

    agent = DQNAgent(state_dim, n_actions, cfg.lr, cfg.gamma, cfg.hidden, cfg.double_dqn)
    buffer = ReplayBuffer(cfg.buffer_size, state_dim, rng)
    sasr = None
    if cfg.algo == "sasr":
        sasr = SASR(state_dim, cfg.lam, cfg.bandwidth, cfg.n_features, cfg.retention,
                    cfg.r_min, cfg.r_max, cfg.beta_sampling, seed=cfg.seed + 10_000)

    # grid over normalised state space for the maps
    edges = np.linspace(-1, 1, cfg.grid_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    gp, gv = np.meshgrid(centers, centers, indexing="ij")
    grid = np.stack([gp.ravel(), gv.ravel()], axis=1)

    log = {"ep_end_step": [], "ep_success": [], "ep_len": [], "ep_env_return": [],
           "eval_step": [], "eval_success": [], "eval_len": [],
           "snap_step": [], "snap_visits": [], "snap_sr_mean": [], "snap_sr_std": [],
           "snap_shaped_sample": [], "loss": []}
    visits = np.zeros((cfg.grid_bins, cfg.grid_bins))

    obs, _ = env.reset(seed=cfg.seed)
    traj, ep_ret, ep_len = [], 0.0, 0
    t0 = time.time()
    for step in range(1, cfg.total_steps + 1):
        s = norm(obs)
        a = agent.act(s, epsilon(cfg, step), rng)
        next_obs, r, term, trunc, _ = env.step(a)
        r_e = env_reward(cfg, r, term)
        buffer.add(s, a, r_e, norm(next_obs), term)
        traj.append(s)
        ep_ret += r_e
        ep_len += 1
        ip = np.clip(np.searchsorted(edges, s[0]) - 1, 0, cfg.grid_bins - 1)
        iv = np.clip(np.searchsorted(edges, s[1]) - 1, 0, cfg.grid_bins - 1)
        visits[ip, iv] += 1
        obs = next_obs

        if term or trunc:
            if sasr is not None:
                # success = goal reached within the time limit (paper Sec. 4.2.1)
                sasr.add_trajectory(np.array(traj), success=bool(term))
            log["ep_end_step"].append(step)
            log["ep_success"].append(float(term))
            log["ep_len"].append(ep_len)
            log["ep_env_return"].append(ep_ret)
            obs, _ = env.reset()
            traj, ep_ret, ep_len = [], 0.0, 0

        if step >= cfg.learning_starts and step % cfg.train_freq == 0:
            batch = buffer.sample(cfg.batch_size)
            rewards = batch["rew"]
            if sasr is not None:
                # shaped reward computed NOW from the latest counts (paper Sec. 4.3)
                rewards = rewards + sasr.shaped_reward(batch["obs"]).astype(np.float32)
            loss = agent.update(batch, rewards)
            if step % 1000 == 0:
                log["loss"].append(loss)

        if step % cfg.target_update == 0:
            agent.sync_target()

        if step % cfg.eval_every == 0:
            sr, ln = evaluate(agent, cfg, norm, seed=cfg.seed * 1000 + step)
            log["eval_step"].append(step)
            log["eval_success"].append(sr)
            log["eval_len"].append(ln)
            if verbose:
                recent = log["ep_success"][-20:]
                extra = f" |D_S|={sasr.size_S} |D_F|={sasr.size_F}" if sasr else ""
                print(f"[{cfg.run_name()} s{cfg.seed}] step {step:>7d}  eps {epsilon(cfg, step):.2f}  "
                      f"train-succ(last20) {np.mean(recent) if recent else 0:.2f}  "
                      f"eval-succ {sr:.2f}  eval-len {ln:.0f}{extra}  ({time.time() - t0:.0f}s)",
                      flush=True)

        if step % cfg.snapshot_every == 0:
            log["snap_step"].append(step)
            log["snap_visits"].append(visits.copy())
            visits[:] = 0
            if sasr is not None:
                st = sasr.grid_stats(grid)
                log["snap_sr_mean"].append(st["mean"].reshape(cfg.grid_bins, cfg.grid_bins))
                log["snap_sr_std"].append(st["std"].reshape(cfg.grid_bins, cfg.grid_bins))
                log["snap_shaped_sample"].append(
                    sasr.shaped_reward(grid).reshape(cfg.grid_bins, cfg.grid_bins))

    env.close()
    log["runtime_s"] = time.time() - t0
    log["grid_edges"] = edges
    return log


def save(cfg: Config, log: dict) -> str:
    d = os.path.join(cfg.out_dir, cfg.run_name())
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump({k: v for k, v in asdict(cfg).items() if k != "seed"}, f, indent=2)
    path = os.path.join(d, f"seed{cfg.seed}.npz")
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in log.items()})
    return path


def _run(cfg: Config) -> str:
    torch.set_num_threads(1)
    log = train(cfg)
    path = save(cfg, log)
    print(f"saved {path}  (final eval success {log['eval_success'][-1]:.2f}, "
          f"{log['runtime_s']:.0f}s)", flush=True)
    return path


def parse_args() -> tuple[Config, list[int], int]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", choices=["dqn", "sasr"], default="sasr")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--workers", type=int, default=1, help="parallel processes (one seed each)")
    p.add_argument("--steps", type=int, default=Config.total_steps)
    p.add_argument("--max-episode-steps", type=int, default=Config.max_episode_steps)
    p.add_argument("--reward", choices=["sparse", "original"], default=Config.reward)
    p.add_argument("--lr", type=float, default=Config.lr)
    p.add_argument("--eps-fraction", type=float, default=Config.eps_fraction)
    p.add_argument("--eps-end", type=float, default=Config.eps_end)
    p.add_argument("--double-dqn", action="store_true")
    p.add_argument("--lam", type=float, default=Config.lam, help="shaped reward weight lambda")
    p.add_argument("--bandwidth", type=float, default=Config.bandwidth, help="kernel bandwidth h")
    p.add_argument("--n-features", type=int, default=Config.n_features, help="RFF dimension M")
    p.add_argument("--retention", type=float, default=Config.retention, help="retention rate phi")
    p.add_argument("--r-min", type=float, default=Config.r_min)
    p.add_argument("--r-max", type=float, default=Config.r_max)
    p.add_argument("--no-beta-sampling", action="store_true",
                   help="ablation: use N_S/(N_S+N_F) instead of sampling from Beta")
    p.add_argument("--eval-every", type=int, default=Config.eval_every)
    p.add_argument("--snapshot-every", type=int, default=Config.snapshot_every)
    p.add_argument("--tag", default="")
    p.add_argument("--out-dir", default=Config.out_dir)
    a = p.parse_args()
    cfg = Config(algo=a.algo, total_steps=a.steps, max_episode_steps=a.max_episode_steps,
                 reward=a.reward, lr=a.lr, eps_fraction=a.eps_fraction, eps_end=a.eps_end,
                 double_dqn=a.double_dqn, lam=a.lam, bandwidth=a.bandwidth,
                 n_features=a.n_features, retention=a.retention, r_min=a.r_min, r_max=a.r_max,
                 beta_sampling=not a.no_beta_sampling, eval_every=a.eval_every,
                 snapshot_every=a.snapshot_every, tag=a.tag, out_dir=a.out_dir)
    return cfg, a.seeds, a.workers


if __name__ == "__main__":
    base, seeds, workers = parse_args()
    cfgs = [Config(**{**asdict(base), "seed": s}) for s in seeds]
    if workers > 1:
        with Pool(workers) as pool:
            pool.map(_run, cfgs)
    else:
        for c in cfgs:
            _run(c)
