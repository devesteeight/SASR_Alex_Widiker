"""Live demo: SASR (Ma et al., ICLR 2025) vs. DQN on sparse-reward MountainCar.

Start:  streamlit run app.py
SASR's success-rate estimate, rebuilt LIVE from recorded trajectories (a few seconds).
The older version with an additional live-training tab is kept as app_full.py.
"""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from sasr import RandomFourierFeatures

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#8e6bd8", "#7a7a7a"]
POS, VEL, GOAL = (-1.2, 0.6), (-0.07, 0.07), 0.5
M_FEATURES = 1000
GRID = 60

st.set_page_config(page_title="SASR demo", layout="wide")
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                     "axes.grid": True, "grid.color": "#e6e6e6", "legend.frameon": False})


def to_real(x_norm, lo, hi):
    return lo + (np.asarray(x_norm) + 1.0) / 2.0 * (hi - lo)


def state_axes(ax):
    ax.axvline(GOAL, color="#333333", lw=1, ls="--")
    ax.set_xlim(*POS)
    ax.set_ylim(*VEL)
    ax.grid(False)
    ax.set_xlabel("position")


# =============================================================================== helpers
@st.cache_data(show_spinner=False)
def load_trajectories(path: str):
    d = np.load(path)
    return d["states"], d["lengths"], d["success"], d["end_step"]


@st.cache_data(show_spinner="Computing RFF features of the recorded states ...")
def episode_feature_sums(path: str, bandwidth: float, retention: float):
    """Per episode: sum of z(s) over the RETAINED states. Cumulative sums then give D_S / D_F
    after any number of episodes instantly."""
    states, lengths, success, _ = load_trajectories(path)
    rng = np.random.default_rng(0)
    rff = RandomFourierFeatures(2, M_FEATURES, bandwidth, rng)
    keep = np.random.default_rng(1).random(len(states)) < retention
    ep_id = np.repeat(np.arange(len(lengths)), lengths)
    sums = np.zeros((len(lengths), M_FEATURES))
    kept_counts = np.bincount(ep_id[keep], minlength=len(lengths))
    idx = np.where(keep)[0]
    for start in range(0, len(idx), 20_000):
        chunk = idx[start:start + 20_000]
        np.add.at(sums, ep_id[chunk], rff(states[chunk]))
    return rff.W, rff.b, sums, kept_counts


def counts_on(points, W, b, sum_s, sum_f):
    z = np.sqrt(2.0 / M_FEATURES) * np.cos(points @ W + b)
    return np.clip(z @ sum_s, 0, None), np.clip(z @ sum_f, 0, None)


def tab_mechanism():
    path = "demo_data/trajectories_seed0.npz"
    if not os.path.exists(path):
        st.warning("demo_data/trajectories_seed0.npz is missing - run `python record_trajectories.py` once.")
        return
    states, lengths, success, end_step = load_trajectories(path)
    n_eps = len(lengths)

    st.markdown(r"**What SASR computes.** Each state's success rate is a Beta distribution "
                r"$\mathrm{Beta}(N_S+1,\ N_F+1)$. The counts $N_S$ and $N_F$ come from a kernel density "
                r"estimate (KDE) over states from successful and failed episodes. The shaped reward is "
                r"$\lambda \cdot f(r)$ with $r \sim \mathrm{Beta}$. Trajectories are from one real "
                r"DQN+SASR training run (seed 0, 50k steps).")

    c1, c2, c3, c4 = st.columns(4)
    first_succ = int(np.argmax(success)) + 1 if success.any() else n_eps
    ep = c1.slider("Training progress: episodes seen", 1, n_eps, min(n_eps, first_succ + 10),
                   help=f"First success in episode {first_succ}")
    retention = c2.select_slider("Retention rate φ", [0.01, 0.03, 0.1, 0.3, 1.0], value=0.1)
    bandwidth = c3.select_slider("Kernel bandwidth h", [0.05, 0.1, 0.2, 0.4, 0.8], value=0.2)
    sample_seed = c4.number_input("Sampling seed (new Beta draw)", 0, 999, 0)
    r_min, r_max = -1.0, 0.0  # range of f used in all experiments

    l1, _ = st.columns([1, 3])
    lam = l1.select_slider("Reward weight λ", [0.0, 0.2, 0.6, 1.0], value=0.6)

    W, b, sums, kept = episode_feature_sums(path, bandwidth, retention)
    s_mask = success[:ep]
    sum_s, sum_f = sums[:ep][s_mask].sum(0), sums[:ep][~s_mask].sum(0)
    size_s, size_f = kept[:ep][s_mask].sum(), kept[:ep][~s_mask].sum()

    g = np.linspace(-1, 1, GRID)
    gp, gv = np.meshgrid(g, g, indexing="ij")
    grid = np.stack([gp.ravel(), gv.ravel()], 1)
    n_s, n_f = counts_on(grid, W, b, sum_s, sum_f)
    a_, b_ = n_s + 1, n_f + 1
    mean = a_ / (a_ + b_)
    std = np.sqrt(a_ * b_ / ((a_ + b_) ** 2 * (a_ + b_ + 1)))
    draw = np.random.default_rng(sample_seed).beta(a_, b_)
    shaped = lam * (r_min + draw * (r_max - r_min))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Episodes seen", ep)
    m2.metric("… of which successful", int(s_mask.sum()))
    m3.metric(r"$|D_S|$ (stored success states)", int(size_s))
    m4.metric(r"$|D_F|$ (stored failure states)", int(size_f))

    ext = [*POS, *VEL]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    panels = [(mean, "Success-rate estimate  E[r]", (0, 1)),
              (std, "Uncertainty  std of Beta", (0, 0.29)),
              (shaped, "One sampled shaped reward  λ·f(r)", (-1.0, 0.0))]
    for ax, (arr, title, lim) in zip(axes, panels):
        im = ax.imshow(arr.reshape(GRID, GRID).T, origin="lower", extent=ext, aspect="auto",
                       cmap="Blues", vmin=lim[0], vmax=lim[1])
        state_axes(ax)
        ax.set_title(title, loc="left")
        fig.colorbar(im, ax=ax, shrink=0.85)
    # last episode's path
    start = end_step[ep - 1] - lengths[ep - 1]
    tr = states[start:end_step[ep - 1]]
    for ax in axes:
        ax.plot(to_real(tr[:, 0], *POS), to_real(tr[:, 1], *VEL), color="#f47230", lw=1,
                label=f"episode {ep} ({'success' if success[ep - 1] else 'failure'})")
    axes[0].set_ylabel("velocity")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# =============================================================================== layout
st.title("SASR: self-adaptive success-rate reward shaping on sparse MountainCar")
st.caption("Ma et al., ICLR 2025 · reward 1 only at the goal, 0 otherwise · 200 steps per episode")
tab_mechanism()
