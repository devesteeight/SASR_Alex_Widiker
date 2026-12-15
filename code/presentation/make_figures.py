"""Figures for the slides. Every figure is computed from the results in ../results or from the
code in this repository. Nothing is redrawn from the paper.

  cd presentation && python make_figures.py        # -> presentation/figures/*.png
"""
from __future__ import annotations

import os
import sys

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta as beta_dist

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from plot import binned_train_success, load  # noqa: E402
from sasr import SASR, RandomFourierFeatures  # noqa: E402
from stats import per_seed  # noqa: E402

OUT = os.path.join(ROOT, "presentation", "figures")
os.makedirs(OUT, exist_ok=True)

INK, MUTED, GRID = "#1F2A44", "#6B7280", "#E5E7EB"
DQN, SASR_C, CONST1, CONST2, NOBETA, POSR, LAM = ("#257DE0", "#F47230", "#00B894", "#F2A600",
                                                   "#8E6BD8", "#EE7FAC", "#7A7A7A")
plt.rcParams.update({
    "font.family": "Calibri", "font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("wrote", name)


def runs(d, r):
    try:
        return load(d, r)
    except FileNotFoundError:
        return None


# --------------------------------------------------------------------------- 1 environment
def fig_env():
    env = gym.make("MountainCar-v0", max_episode_steps=200)
    rng = np.random.default_rng(0)
    n, succ = 500, 0
    for i in range(n):
        env.reset(seed=i)
        done = False
        while not done:
            _, _, term, trunc, _ = env.step(int(rng.integers(3)))
            done = term or trunc
        succ += term
    env.close()

    x = np.linspace(-1.2, 0.6, 400)
    y = np.sin(3 * x) * 0.45 + 0.55
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.fill_between(x, 0, y, color="#DCE6F2")
    ax.plot(x, y, color=INK, lw=2.5)
    cx = -0.5
    ax.plot(cx, np.sin(3 * cx) * 0.45 + 0.6, "s", ms=18, color=SASR_C)
    gx = 0.5
    gy = np.sin(3 * gx) * 0.45 + 0.55
    ax.plot([gx, gx], [gy, gy + 0.3], color=INK, lw=2)
    ax.fill([gx, gx + 0.12, gx], [gy + 0.3, gy + 0.25, gy + 0.2], color="#00B894")
    ax.text(gx - 0.05, gy + 0.2, "goal: reward = 1\n(episode ends)", fontsize=15, ha="right")
    ax.annotate("start in the valley\nreward = 0 every step", (cx, 0.15), (-1.15, 1.12), fontsize=15,
                arrowprops=dict(arrowstyle="->", color=INK))
    ax.text(-1.15, -0.2, f"Random policy: {succ}/{n} episodes reach the goal in 200 steps",
            fontsize=14, color=MUTED)
    ax.set_xlim(-1.2, 0.65)
    ax.set_ylim(-0.3, 1.45)
    ax.axis("off")
    save(fig, "env.png")
    return succ, n


# --------------------------------------------------------------------------- 2 beta
def fig_beta():
    x = np.linspace(0.001, 0.999, 500)
    cases = [((0, 0), "no data: Beta(1, 1)", "#9CA3AF"),
             ((1, 4), "early: N_S=1, N_F=4", "#84B9F3"),
             ((10, 40), "later: N_S=10, N_F=40", "#257DE0"),
             ((100, 400), "late: N_S=100, N_F=400", "#0E3D7E")]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    rng = np.random.default_rng(3)
    for k, ((s, f), lab, c) in enumerate(cases):
        ax.plot(x, beta_dist.pdf(x, s + 1, f + 1), color=c, lw=2.5, label=lab)
        draws = rng.beta(s + 1, f + 1, 12)
        ax.plot(draws, np.full_like(draws, -1.2 - 0.9 * k), "|", color=c, ms=14, mew=2)
    ax.axvline(0.2, color=SASR_C, ls="--", lw=1.5)
    ax.text(0.215, 21, "true success\nrate 0.2", color=SASR_C, fontsize=13)
    ax.set_xlabel("success rate r of a state")
    ax.set_ylabel("density")
    ax.set_ylim(-4.6, 24)
    ax.set_yticks([0, 10, 20])
    ax.legend(loc="upper right", fontsize=13)
    ax.text(0.99, -4.4, "ticks = sampled rewards", ha="right", fontsize=12, color=MUTED)
    save(fig, "beta.png")


# --------------------------------------------------------------------------- 3 rff
def fig_rff():
    h = 0.2
    d = np.linspace(0, 0.8, 200)
    pts = np.stack([d, np.zeros_like(d)], 1)
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.plot(d, np.exp(-d ** 2 / (2 * h ** 2)), color=INK, lw=3, label="exact Gaussian kernel")
    for M, c in ((50, "#84B9F3"), (1000, SASR_C)):
        rff = RandomFourierFeatures(2, M, h, np.random.default_rng(1))
        k = rff(pts) @ rff(np.zeros((1, 2)))[0]
        ax.plot(d, k, color=c, lw=2, label=f"RFF, M = {M}")
    ax.set_xlabel("distance ||s - s'||  (normalised states, h = 0.2)")
    ax.set_ylabel("K(s, s')")
    ax.legend(fontsize=13)
    save(fig, "rff.png")


# --------------------------------------------------------------------------- 4 mechanism maps
def fig_mechanism():
    d = np.load("demo_data/trajectories_seed0.npz")
    states, lengths, success = d["states"], d["lengths"], d["success"]
    ends = np.cumsum(lengths)
    first = int(np.argmax(success))
    checkpoints = [first + 5, len(lengths)]
    g = np.linspace(-1, 1, 60)
    gp, gv = np.meshgrid(g, g, indexing="ij")
    grid = np.stack([gp.ravel(), gv.ravel()], 1)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.2), sharex=True, sharey=True)
    for c, ep in enumerate(checkpoints):
        s = SASR(2, seed=0)
        for i in range(ep):
            s.add_trajectory(states[ends[i] - lengths[i]:ends[i]], bool(success[i]))
        st = s.grid_stats(grid)
        for r, (key, title, lim) in enumerate((("mean", "success-rate estimate", (0, 1)),
                                               ("std", "uncertainty (std of Beta)", (0, 0.29)))):
            ax = axes[r, c]
            im = ax.imshow(st[key].reshape(60, 60).T, origin="lower", aspect="auto", cmap="Blues",
                           extent=[-1.2, 0.6, -0.07, 0.07], vmin=lim[0], vmax=lim[1])
            ax.axvline(0.5, color=INK, ls="--", lw=1)
            ax.grid(False)
            if r == 0:
                ax.set_title(f"after {ep} episodes ({int(success[:ep].sum())} successful)", fontsize=14)
            if c == 0:
                ax.set_ylabel(f"{title}\nvelocity", fontsize=13)
            if r == 1:
                ax.set_xlabel("position")
            if c == 1:
                fig.colorbar(im, ax=axes[r, :].tolist(), shrink=0.9)
    save(fig, "mechanism.png")


# --------------------------------------------------------------------------- curves
def curves(series, name, title_left="Training episodes reaching the goal",
           title_right="Greedy evaluation success", figsize=(12, 4.3), bin_size=2000):
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
    for logs, lab, col in series:
        total = int(max(l["eval_step"][-1] for l in logs))
        x, _ = binned_train_success(logs[0], total, bin_size)
        ys = np.array([binned_train_success(l, total, bin_size)[1] for l in logs])
        ev = np.array([l["eval_success"] for l in logs])
        for ax, xx, yy in ((axes[0], x, ys), (axes[1], logs[0]["eval_step"], ev)):
            mu, sd = np.nanmean(yy, 0), np.nanstd(yy, 0)
            ax.plot(xx / 1e3, mu, color=col, lw=2.5, label=f"{lab}")
            ax.fill_between(xx / 1e3, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color=col,
                            alpha=0.12, lw=0)
    axes[0].set_title(title_left, loc="left")
    axes[1].set_title(title_right, loc="left")
    axes[0].set_ylabel("success rate\n(mean ± std, 10 seeds)")
    for ax in axes:
        ax.set_xlabel("environment steps (×1000)")
        ax.set_ylim(-0.03, 1.03)
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=14)
    save(fig, name)


def strip(series, name, metric="final_success", ylabel="final success\n(mean of last 4 evals)",
          figsize=(12, 4.0)):
    fig, ax = plt.subplots(figsize=figsize)
    rng = np.random.default_rng(0)
    for i, (logs, lab, col) in enumerate(series):
        v = per_seed(logs)[metric]
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=70, color=col, alpha=0.85,
                   edgecolor="white", linewidth=1.5, zorder=3)
        ax.plot([i - 0.25, i + 0.25], [v.mean()] * 2, color=INK, lw=3, zorder=4)
        ax.text(i, 1.12, f"mean {v.mean():.2f}", ha="center", fontsize=14)
    ax.set_xticks(range(len(series)), [s[1] for s in series], fontsize=14)
    ax.set_ylim(-0.08, 1.2)
    ax.set_yticks([0, 0.5, 1])
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    save(fig, name)


def fig_equations():
    eqs = {
        "eq_reward.png": r"$r^{SASR}_t \;=\; r^{E}_t \;+\; \lambda \cdot f\left(\frac{N_S(s_t)}{N_S(s_t)+N_F(s_t)}\right),\qquad f(x)=R_{min}+x\,(R_{max}-R_{min})$",
        "eq_beta.png": r"$r_S(s) \;\sim\; \mathrm{Beta}\left(N_S(s)+1,\; N_F(s)+1\right)$",
        "eq_kde.png": r"$N_X(s) \;=\; \sum_{s_j \in D_X} \exp\left(-\frac{\Vert s-s_j \Vert^2}{2h^2}\right) \;\approx\; z(s)^{T} \sum_{s_j \in D_X} z(s_j),\qquad z(s)=\sqrt{2/M}\,\cos(W^{T} s+b)$",
    }
    for name, tex in eqs.items():
        fig = plt.figure(figsize=(0.1, 0.1))
        fig.text(0, 0, tex, fontsize=24, color=INK)
        fig.savefig(os.path.join(OUT, name), transparent=True, bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)
        print("wrote", name)


def main():
    fig_equations()
    succ, n = fig_env()
    fig_beta()
    fig_rff()
    fig_mechanism()

    dqn = runs("results/main_100k", "dqn")
    sasr = runs("results/main_100k", "sasr")
    pos = runs("results/main_100k", "sasr_pos")
    c3 = runs("results/control_100k", "penalty_0.3")
    c6 = runs("results/control_100k", "penalty_0.6")
    nob = runs("results/ablation_100k", "sasr_nobeta")
    l02 = runs("results/ablation_100k", "sasr_lam0.2")
    l10 = runs("results/ablation_100k", "sasr_lam1.0")

    curves([(dqn, "DQN", DQN), (sasr, "DQN + SASR", SASR_C)], "main_curves.png", figsize=(10, 4.6))
    curves([(sasr, "SASR, f in [-1, 0]", SASR_C), (pos, "SASR, f in [0, 1]", POSR)], "range_curves.png",
           figsize=(10, 4.4))
    series = [(dqn, "DQN", DQN), (sasr, "DQN + SASR", SASR_C), (c3, "const −0.3", CONST1),
              (c6, "const −0.6", CONST2)]
    if nob and len(nob) == 10:
        series.append((nob, "SASR w/o Beta", NOBETA))
        curves([(dqn, "DQN", DQN), (sasr, "SASR (Beta sampling)", SASR_C),
                (nob, "SASR w/o Beta sampling", NOBETA)], "beta_ablation_curves.png")
    series.append((pos, "SASR f in [0, 1]", POSR))
    strip(series, "final_strip.png")
    if l02 and l10 and len(l02) == 10 and len(l10) == 10:
        strip([(dqn, "λ = 0 (DQN)", DQN), (l02, "λ = 0.2", LAM), (sasr, "λ = 0.6", SASR_C),
               (l10, "λ = 1.0", LAM)], "lambda_strip.png", figsize=(9, 3.8))
    print(f"random policy success: {succ}/{n}")


if __name__ == "__main__":
    main()
