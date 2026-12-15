"""Statistical comparison of runs over seeds (no new training needed).

Per seed we compute three numbers:
  * steps_to_solve : first env step at which the greedy evaluation reached 100 % success
                     (runs that never got there count as total_steps + eval_every, i.e. "censored")
  * final_success  : mean greedy eval success over the last 20k steps (last 4 evaluations)
  * auc            : mean greedy eval success over the whole run (area under the curve)

For each run vs. a reference run we report the mean difference, a 95 % bootstrap CI of the mean
difference, and a two-sided Mann-Whitney U test (non-parametric, OK for n = 10 and for the
bimodal 0/1 outcomes seen here). No correction for multiple comparisons is applied - read the
p-values with that in mind.

  python stats.py --ref results/main_100k:sasr:SASR \
      --runs results/main_100k:dqn:DQN results/control_100k:penalty_0.3:"const -0.3"
"""
from __future__ import annotations

import argparse

import numpy as np
from scipy.stats import mannwhitneyu

from plot import load

METRICS = ["steps_to_solve", "final_success", "auc"]


def parse_spec(spec: str) -> tuple[str, str, str]:
    parts = spec.split(":")
    if len(parts) >= 2 and len(parts[0]) == 1 and parts[1].startswith(("/", "\\")):
        parts = [parts[0] + ":" + parts[1]] + parts[2:]
    return parts[0], parts[1], (parts[2] if len(parts) > 2 else parts[1])


def per_seed(logs: list[dict], last_k: int = 4) -> dict[str, np.ndarray]:
    out = {m: [] for m in METRICS}
    for l in logs:
        steps, succ = l["eval_step"], l["eval_success"]
        hit = np.where(succ >= 1.0)[0]
        censor = steps[-1] + (steps[1] - steps[0])
        out["steps_to_solve"].append(steps[hit[0]] if len(hit) else censor)
        out["final_success"].append(succ[-last_k:].mean())
        out["auc"].append(succ.mean())
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def bootstrap_ci(a: np.ndarray, b: np.ndarray, n: int = 10_000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    da = rng.choice(a, size=(n, len(a))).mean(1)
    db = rng.choice(b, size=(n, len(b))).mean(1)
    return tuple(np.percentile(da - db, [2.5, 97.5]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref", required=True, help="<results_dir>:<run>[:<label>] reference run")
    p.add_argument("--runs", nargs="+", required=True)
    a = p.parse_args()

    rd, rr, rl = parse_spec(a.ref)
    ref = per_seed(load(rd, rr))
    print(f"Reference: {rl} (n={len(ref['auc'])})\n")
    print("Per-run means (+- std over seeds):")
    rows = [(rl, ref)]
    for spec in a.runs:
        d, r, lab = parse_spec(spec)
        rows.append((lab, per_seed(load(d, r))))
    print(f"  {'run':<28}{'n':>3}  {'steps_to_solve (k)':>20}{'final_success':>16}{'auc':>14}")
    for lab, m in rows:
        print(f"  {lab:<28}{len(m['auc']):>3}  "
              f"{m['steps_to_solve'].mean() / 1e3:>11.1f} +- {m['steps_to_solve'].std() / 1e3:<6.1f}"
              f"{m['final_success'].mean():>9.2f} +- {m['final_success'].std():.2f}"
              f"{m['auc'].mean():>8.2f} +- {m['auc'].std():.2f}")

    print(f"\nDifference run - {rl}: mean [95% bootstrap CI], Mann-Whitney U two-sided p")
    for lab, m in rows[1:]:
        print(f"  {lab}")
        for k in METRICS:
            x, y = m[k], ref[k]
            scale = 1e3 if k == "steps_to_solve" else 1.0
            lo, hi = bootstrap_ci(x, y)
            pval = mannwhitneyu(x, y, alternative="two-sided").pvalue
            unit = "k steps" if k == "steps_to_solve" else ""
            print(f"    {k:<15} {(x.mean() - y.mean()) / scale:>+7.2f} [{lo / scale:+.2f}, {hi / scale:+.2f}] {unit:<8} p = {pval:.4f}")


if __name__ == "__main__":
    main()
