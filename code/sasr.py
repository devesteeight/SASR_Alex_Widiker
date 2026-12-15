"""SASR: Self-Adaptive Success Rate based reward shaping (Ma et al., ICLR 2025).

Faithful, simplified re-implementation of Section 4 / Algorithm 1 of the paper:

  * Two state buffers D_S (states from successful trajectories) and D_F (failed ones),
    filled with a retention rate phi (only a random fraction phi of states is stored).
  * Success / failure "counts" of a state are estimated with a Gaussian KDE that is
    approximated by Random Fourier Features (RFF):
        K(s_i, s_j) ~= z(s_i)^T z(s_j),   z(s) = sqrt(2/M) * cos(W^T s + b)
        W ~ N(0, h^-2 I),  b ~ U(0, 2*pi)                                 (Eq. 8, 9)
        N_X(s) = sum_{s_j in D_X} K(s, s_j) = z(s)^T sum_j z(s_j)          (Alg. 1, l.12-13)
  * The success rate is sampled from Beta(N_S + 1, N_F + 1)                (Eq. 5)
  * Shaped reward: R_S(s) = f(r) = R_min + r * (R_max - R_min)              (Eq. 4)
    Total reward:  r_E + lambda * R_S(s)                                    (Eq. 3)

Implementation trick: because N_X(s) = z(s)^T (sum_j z(s_j)), we never store the
buffers themselves - only the running feature sum (an M-dim vector per buffer).
This is mathematically identical to Alg. 1 and makes a count query O(M).
"""
from __future__ import annotations

import numpy as np


class RandomFourierFeatures:
    """z(s) such that z(x)^T z(y) ~= exp(-||x - y||^2 / (2 h^2))."""

    def __init__(self, state_dim: int, n_features: int = 1000, bandwidth: float = 0.2,
                 rng: np.random.Generator | None = None):
        rng = rng if rng is not None else np.random.default_rng()
        self.W = rng.normal(0.0, 1.0 / bandwidth, size=(state_dim, n_features))
        self.b = rng.uniform(0.0, 2.0 * np.pi, size=n_features)
        self.scale = np.sqrt(2.0 / n_features)

    def __call__(self, states: np.ndarray) -> np.ndarray:
        states = np.atleast_2d(states)
        return self.scale * np.cos(states @ self.W + self.b)


class SASR:
    def __init__(self, state_dim: int, lam: float = 0.6, bandwidth: float = 0.2,
                 n_features: int = 1000, retention: float = 0.1,
                 r_min: float = 0.0, r_max: float = 1.0,
                 use_beta_sampling: bool = True, seed: int | None = None):
        self.rng = np.random.default_rng(seed)
        self.rff = RandomFourierFeatures(state_dim, n_features, bandwidth, self.rng)
        self.lam = lam
        self.retention = retention
        self.r_min, self.r_max = r_min, r_max
        self.use_beta_sampling = use_beta_sampling
        # Running feature sums of D_S and D_F (replace the raw buffers, see docstring).
        self.sum_S = np.zeros(n_features)
        self.sum_F = np.zeros(n_features)
        self.size_S = 0  # |D_S|, only for logging
        self.size_F = 0  # |D_F|

    # ------------------------------------------------------------------ buffers
    def add_trajectory(self, states: np.ndarray, success: bool) -> None:
        """Alg. 1, lines 7-8: put the trajectory's states into D_S or D_F (with retention phi)."""
        states = np.asarray(states)
        keep = self.rng.random(len(states)) < self.retention
        kept = states[keep]
        if len(kept) == 0:
            return
        feat_sum = self.rff(kept).sum(axis=0)
        if success:
            self.sum_S += feat_sum
            self.size_S += len(kept)
        else:
            self.sum_F += feat_sum
            self.size_F += len(kept)

    # ------------------------------------------------------------------ queries
    def counts(self, states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Estimated N_S(s), N_F(s). RFF can give tiny negative values -> clip at 0."""
        z = self.rff(states)
        n_s = np.clip(z @ self.sum_S, 0.0, None)
        n_f = np.clip(z @ self.sum_F, 0.0, None)
        return n_s, n_f

    def success_rate(self, states: np.ndarray, sample: bool = True) -> np.ndarray:
        n_s, n_f = self.counts(states)
        if self.use_beta_sampling and sample:
            return self.rng.beta(n_s + 1.0, n_f + 1.0)          # Eq. 5
        # Ablation "w/o Beta sampling" (Sec. 5.3): deterministic N_S / (N_S + N_F).
        # Unvisited states (N_S + N_F = 0) get 0.
        return n_s / np.maximum(n_s + n_f, 1e-8)

    def shaped_reward(self, states: np.ndarray, sample: bool = True) -> np.ndarray:
        """lambda * f(r_S): the term that is added to the environment reward (Eq. 3)."""
        r = self.success_rate(states, sample)
        return self.lam * (self.r_min + r * (self.r_max - self.r_min))

    # ------------------------------------------------------------------ analysis
    def grid_stats(self, grid_states: np.ndarray) -> dict:
        """Beta mean / std and total count on a grid of states (for plots like Fig. 4)."""
        n_s, n_f = self.counts(grid_states)
        a, b = n_s + 1.0, n_f + 1.0
        mean = a / (a + b)
        std = np.sqrt(a * b / ((a + b) ** 2 * (a + b + 1.0)))
        return {"mean": mean, "std": std, "n_s": n_s, "n_f": n_f}
