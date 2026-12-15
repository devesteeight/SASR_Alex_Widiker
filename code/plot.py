"""Plot results written by train.py.

  python plot.py --runs dqn sasr                     # learning curves + state visitation
  python plot.py --runs dqn sasr sasr_nobeta --out figures
"""
from __future__ import annotations

import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

# fixed categorical order (colour follows the run, not its rank)
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
POS_RANGE, VEL_RANGE, GOAL_POS = (-1.2, 0.6), (-0.07, 0.07), 0.5

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#333333",
    "xtick.color": "#555555", "ytick.color": "#555555",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
    "font.size": 10, "legend.frameon": False,
})


def load(results_dir: str, run: str) -> list[dict]:
    files = sorted(glob.glob(os.path.join(results_dir, run, "seed*.npz")))
    if not files:
        raise FileNotFoundError(f"no results for '{run}' in {results_dir}")
    return [dict(np.load(f, allow_pickle=True)) for f in files]


def binned_train_success(log: dict, total: int, bin_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Fraction of training episodes that ended at the goal, per bin of env steps."""
    ends, succ = log["ep_end_step"], log["ep_success"]
    edges = np.arange(0, total + bin_size, bin_size)
    vals = np.full(len(edges) - 1, np.nan)
    for i in range(len(edges) - 1):
        m = (ends > edges[i]) & (ends <= edges[i + 1])
        if m.any():
            vals[i] = succ[m].mean()
    return edges[1:], vals


def mean_band(ax, x, ys, color, label):
    ys = np.asarray(ys, dtype=float)
    mu, sd = np.nanmean(ys, 0), np.nanstd(ys, 0)
    ax.plot(x, mu, color=color, lw=2, label=f"{label} (n={len(ys)})")
    ax.fill_between(x, mu - sd, mu + sd, color=color, alpha=0.15, lw=0)


def plot_curves(data: dict, out: str, bin_size: int):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for i, (run, logs) in enumerate(data.items()):
        c = PALETTE[i % len(PALETTE)]
        total = int(max(l["eval_step"][-1] for l in logs))
        x, _ = binned_train_success(logs[0], total, bin_size)
        mean_band(axes[0], x / 1e3, [binned_train_success(l, total, bin_size)[1] for l in logs], c, run)
        mean_band(axes[1], logs[0]["eval_step"] / 1e3, [l["eval_success"] for l in logs], c, run)
    axes[0].set_title("Training episodes reaching the goal", loc="left")
    axes[1].set_title("Greedy evaluation success rate", loc="left")
    for ax in axes:
        ax.set_xlabel("Environment steps (×10³)")
        ax.set_ylim(-0.03, 1.03)
    axes[0].set_ylabel("Success rate (mean ± std over seeds)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 5), frameon=False)
    fig.savefig(os.path.join(out, "learning_curves.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def _state_axes(ax):
    ax.axvline(GOAL_POS, color="#333333", lw=1, ls="--")
    ax.set_xlim(*POS_RANGE)
    ax.set_ylim(*VEL_RANGE)
    ax.grid(False)


def plot_visitation(data: dict, out: str, seed_idx: int = 0):
    """Analogue of paper Fig. 5: where does the agent go during each training window?"""
    runs = list(data)
    steps = data[runs[0]][seed_idx]["snap_step"]
    fig, axes = plt.subplots(len(runs), len(steps), figsize=(2.6 * len(steps), 2.3 * len(runs)),
                             squeeze=False, sharex=True, sharey=True)
    ext = [*POS_RANGE, *VEL_RANGE]
    vmax = max(l["snap_visits"].max() for logs in data.values() for l in logs[seed_idx:seed_idx + 1])
    for r, run in enumerate(runs):
        log = data[run][seed_idx]
        for c, st in enumerate(log["snap_step"]):
            ax = axes[r, c]
            v = log["snap_visits"][c].T + 1e-9
            im = ax.imshow(v, origin="lower", extent=ext, aspect="auto", cmap="Blues",
                           norm=LogNorm(vmin=1, vmax=vmax))
            _state_axes(ax)
            if r == 0:
                prev = log["snap_step"][c - 1] if c else 0
                ax.set_title(f"{prev / 1e3:.0f}k–{st / 1e3:.0f}k steps", fontsize=9)
            if c == 0:
                ax.set_ylabel(f"{run}\nvelocity")
            if r == len(runs) - 1:
                ax.set_xlabel("position")
    fig.colorbar(im, ax=axes, shrink=0.8, label="visits (log)")
    fig.suptitle("State visitation per training window (dashed line = goal)", x=0.01, ha="left")
    fig.savefig(os.path.join(out, "state_visitation.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_sasr_maps(run: str, logs: list[dict], out: str, seed_idx: int = 0):
    """Analogue of paper Fig. 4: Beta mean / Beta std / one sampled shaped reward over the state space."""
    log = logs[seed_idx]
    if len(log["snap_sr_mean"]) == 0:
        return
    steps = log["snap_step"]
    rows = [("snap_sr_mean", "Beta mean\n(success rate)", "Blues", (0, 1)),
            ("snap_sr_std", "Beta std\n(uncertainty)", "Blues", (0, 0.29)),
            ("snap_shaped_sample", "sampled\nλ·f(r)", "Blues", None)]
    fig, axes = plt.subplots(3, len(steps), figsize=(2.6 * len(steps), 6.6), squeeze=False,
                             sharex=True, sharey=True)
    ext = [*POS_RANGE, *VEL_RANGE]
    for r, (key, name, cmap, lim) in enumerate(rows):
        arr = log[key]
        lo, hi = lim if lim else (arr.min(), arr.max())
        for c, st in enumerate(steps):
            ax = axes[r, c]
            im = ax.imshow(arr[c].T, origin="lower", extent=ext, aspect="auto", cmap=cmap,
                           vmin=lo, vmax=hi)
            _state_axes(ax)
            if r == 0:
                ax.set_title(f"after {st / 1e3:.0f}k steps", fontsize=9)
            if c == 0:
                ax.set_ylabel(f"{name}\nvelocity")
            if r == 2:
                ax.set_xlabel("position")
        fig.colorbar(im, ax=axes[r, :].tolist(), shrink=0.9)
    fig.suptitle(f"SASR estimates over the state space ({run}, seed {seed_idx})", x=0.01, ha="left")
    fig.savefig(os.path.join(out, f"sasr_maps_{run}.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def summary(data: dict):
    print(f"{'run':<20}{'seeds':>6}{'first eval succ=1 (k steps)':>30}{'final eval succ':>18}{'runtime/seed':>14}")
    for run, logs in data.items():
        firsts = []
        for l in logs:
            hit = np.where(l["eval_success"] >= 1.0)[0]
            firsts.append(l["eval_step"][hit[0]] / 1e3 if len(hit) else np.nan)
        fin = [l["eval_success"][-1] for l in logs]
        rt = np.mean([float(l["runtime_s"]) for l in logs])
        print(f"{run:<20}{len(logs):>6}{np.nanmean(firsts):>22.1f} ({np.isnan(firsts).sum()} never)"
              f"{np.mean(fin):>12.2f} +- {np.std(fin):.2f}{rt:>10.0f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=["dqn", "sasr"])
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="figures")
    p.add_argument("--bin", type=int, default=2000, help="bin size (steps) for training success")
    p.add_argument("--seed-idx", type=int, default=0, help="which seed to show in the maps")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = {r: load(a.results, r) for r in a.runs}
    plot_curves(data, a.out, a.bin)
    plot_visitation(data, a.out, a.seed_idx)
    for r, logs in data.items():
        plot_sasr_maps(r, logs, a.out, a.seed_idx)
    summary(data)
    print(f"figures written to {a.out}/")
