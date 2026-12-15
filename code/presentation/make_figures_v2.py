"""Extra figures for the second version of the slides (make_deck_v2.py).

Reuses style and helpers of make_figures.py; writes only to presentation/figures_v2 so the
figures of the first version stay unchanged. Every figure is computed from ../results,
../demo_data or the code in this repository.

  cd presentation && python make_figures.py && python make_figures_v2.py
"""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta as beta_dist

import make_figures as mf  # sets the matplotlib style, ROOT and sys.path
from sasr import RandomFourierFeatures
from stats import per_seed

OUT = os.path.join(mf.ROOT, "presentation", "figures_v2")
os.makedirs(OUT, exist_ok=True)
INK, MUTED = mf.INK, mf.MUTED
NOTE = "#B03A00"


def save(fig, name, **kw):
    fig.savefig(os.path.join(OUT, name), **kw)
    plt.close(fig)
    print("wrote", name)


# --------------------------------------------------------------------------- equations
def equations():
    eqs = {
        "eq_reward.png": r"$r_t \;=\; r^{E}_t \;+\; \lambda \cdot f\,(r^{S}_t),\qquad f(x)=R_{min}+x\cdot(R_{max}-R_{min})$",
        "eq_beta.png": r"$r^{S}_t \;\sim\; \mathrm{Beta}\,(\,N_S(s_t)+1,\; N_F(s_t)+1\,)$",
        "eq_kde.png": r"$N_S(s) \;=\; \sum_{s_j \in D_S} \exp\left(-\frac{\Vert s-s_j \Vert^2}{2h^2}\right)\qquad(N_F$ the same with $D_F)$",
        "eq_mean.png": r"$\mathrm{mean} \;=\; \frac{\alpha}{\alpha+\beta}\quad\mathrm{for}\quad \mathrm{Beta}(\alpha,\beta)$",
    }
    for name, tex in eqs.items():
        fig = plt.figure(figsize=(0.1, 0.1))
        fig.text(0, 0, tex, fontsize=24, color=INK)
        save(fig, name, transparent=True, bbox_inches="tight", pad_inches=0.05)
    fig = plt.figure(figsize=(0.1, 0.1))  # light version for the dark quiz slide
    fig.text(0, 0, eqs["eq_mean.png"], fontsize=24, color="white")
    save(fig, "eq_mean_light.png", transparent=True, bbox_inches="tight", pad_inches=0.05)


# --------------------------------------------------------------------------- beta curves
def beta_curves():
    x = np.linspace(0.001, 0.999, 500)
    cases = [((0, 0), r"no data: Beta(1, 1)", "#9CA3AF"),
             ((1, 4), r"early: $N_S$ = 1, $N_F$ = 4", "#84B9F3"),
             ((10, 40), r"middle: $N_S$ = 10, $N_F$ = 40", "#257DE0"),
             ((100, 400), r"late: $N_S$ = 100, $N_F$ = 400", "#0E3D7E")]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    rng = np.random.default_rng(3)
    for k, ((s, f), lab, c) in enumerate(cases):
        ax.plot(x, beta_dist.pdf(x, s + 1, f + 1), color=c, lw=2.5, label=lab)
        draws = rng.beta(s + 1, f + 1, 12)
        ax.plot(draws, np.full_like(draws, -1.2 - 0.9 * k), "|", color=c, ms=14, mew=2)
    ax.axvline(0.2, color=mf.SASR_C, ls="--", lw=1.5)
    ax.text(0.215, 21, "true success\nrate 0.2", color=mf.SASR_C, fontsize=13)
    ax.set_xlabel("success rate r of a state")
    ax.set_ylabel("probability density")
    ax.set_ylim(-4.6, 24)
    ax.set_yticks([0, 10, 20])
    ax.legend(loc="upper right", fontsize=13)
    ax.text(0.99, -4.4, "ticks = sampled values", ha="right", fontsize=12, color=MUTED)
    save(fig, "beta.png")


# --------------------------------------------------------------------------- control strip
def control_strip():
    dqn, sasr = mf.runs("results/main_100k", "dqn"), mf.runs("results/main_100k", "sasr")
    pos = mf.runs("results/main_100k", "sasr_pos")
    c6 = mf.runs("results/control_100k", "penalty_0.6")
    nob = mf.runs("results/ablation_100k", "sasr_nobeta")
    series = [(dqn, "DQN", mf.DQN), (sasr, "DQN + SASR", mf.SASR_C), (c6, "constant −0.6", mf.CONST2),
              (nob, "SASR without Beta", mf.NOBETA), (pos, "SASR, f in [0, 1]", mf.POSR)]
    fig, ax = plt.subplots(figsize=(12, 4.0))
    rng = np.random.default_rng(0)
    for i, (logs, lab, col) in enumerate(series):
        v = per_seed(logs)["final_success"]
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=70, color=col, alpha=0.85,
                   edgecolor="white", linewidth=1.5, zorder=3)
        ax.plot([i - 0.25, i + 0.25], [v.mean()] * 2, color=INK, lw=3, zorder=4)
        ax.text(i, 1.12, f"mean {v.mean():.2f}", ha="center", fontsize=14)
    ax.set_xticks(range(len(series)), [s[1] for s in series], fontsize=14)
    ax.set_ylim(-0.08, 1.2)
    ax.set_yticks([0, 0.5, 1])
    ax.set_ylabel("success rate,\nlast 20k steps")
    ax.grid(axis="x", visible=False)
    save(fig, "control_strip.png")


# --------------------------------------------------------------------------- demo guide
def demo_guide(ep=150):
    """The three maps of app tab 1 after `ep` episodes, with the example states A, B, C."""
    POS, VEL, GOAL, M, GRID = (-1.2, 0.6), (-0.07, 0.07), 0.5, 1000, 60
    d = np.load(os.path.join(mf.ROOT, "demo_data", "trajectories_seed0.npz"))
    states, lengths, success = d["states"], d["lengths"], d["success"]
    rff = RandomFourierFeatures(2, M, 0.2, np.random.default_rng(0))   # same seeds as app.py
    keep = np.random.default_rng(1).random(len(states)) < 0.1
    ep_id = np.repeat(np.arange(len(lengths)), lengths)
    idx = np.where(keep & (ep_id < ep))[0]
    z = rff(states[idx])
    succ_state = success[ep_id[idx]]
    ss, sf = z[succ_state].sum(0), z[~succ_state].sum(0)

    def counts(p):
        zz = np.sqrt(2 / M) * np.cos(p @ rff.W + rff.b)
        return np.clip(zz @ ss, 0, None), np.clip(zz @ sf, 0, None)

    g = np.linspace(-1, 1, GRID)
    gp, gv = np.meshgrid(g, g, indexing="ij")
    ns, nf = counts(np.stack([gp.ravel(), gv.ravel()], 1))
    a, b = ns + 1, nf + 1
    mean, std = a / (a + b), np.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
    shaped = 0.6 * (-1 + np.random.default_rng(0).beta(a, b))
    P = [("A", "valley, standing still", -0.5, 0.0, mf.DQN),
         ("B", "left hill, fast to the right", -1.0, 0.04, mf.CONST1),
         ("C", "near the goal, moving right", 0.4, 0.04, mf.SASR_C)]
    BB = dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9)
    note = dict(fontsize=12, color=NOTE, bbox=BB, arrowprops=dict(arrowstyle="->", color=NOTE, lw=1.5))
    titles = ["① success rate (mean)\ndark = often leads to the goal",
              "② uncertainty (std)\ndark = SASR does not know",
              "③ one sampled reward  λ·f(r)\ndark = small penalty, white = −0.6"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.9), sharey=True)
    for k, (ax, (arr, lim)) in enumerate(zip(axes, [(mean, (0, 1)), (std, (0, .29)), (shaped, (-0.6, 0))])):
        im = ax.imshow(arr.reshape(GRID, GRID).T, origin="lower", extent=[*POS, *VEL], aspect="auto",
                       cmap="Blues", vmin=lim[0], vmax=lim[1])
        fig.colorbar(im, ax=ax, shrink=0.85)
        ax.axvline(GOAL, color=INK, ls="--", lw=1.2)
        ax.text(GOAL - 0.03, 0.062, "goal", ha="right", fontsize=12)
        ax.set_title(titles[k], loc="left", fontsize=14)
        ax.set_xlabel("position")
        ax.grid(False)
        for lab, _, p, v, c in P:
            ax.plot(p, v, "o", ms=19, mfc="white", mec=c, mew=3)
            ax.text(p, v, lab, ha="center", va="center", fontsize=12, fontweight="bold", color=c)
    axes[0].set_ylabel("velocity")
    axes[0].annotate("dark ring =\nsuccessful swing", (-0.45, -0.062), (-1.15, -0.032), **note)
    axes[1].annotate("never visited", (0.55, 0.058), (-0.35, 0.052), **note)
    axes[2].annotate("noise where\nSASR is unsure", (0.47, -0.05), (-0.75, -0.03), **note)
    fig.tight_layout()
    save(fig, "demo_guide.png")

    pn, pf = counts(np.array([[2 * (p - POS[0]) / 1.8 - 1, 2 * (v - VEL[0]) / 0.14 - 1] for *_, p, v, _ in P]))
    return {lab: (float(n_s), float(n_f)) for (lab, *_), n_s, n_f in zip(P, pn, pf)}


if __name__ == "__main__":
    equations()
    beta_curves()
    control_strip()
    print("demo guide counts (A, B, C):", demo_guide())
