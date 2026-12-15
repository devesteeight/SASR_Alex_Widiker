# Paper lecture SASR: DQN vs. DQN + SASR on sparse-reward MountainCar

Paper: Ma et al., "Highly Efficient Self-Adaptive Reward Shaping for Reinforcement Learning",
ICLR 2025 ([arXiv 2408.03029](https://arxiv.org/abs/2408.03029)). Course topic: Deep reinforcement learning.

| Folder | Content |
|---|---|
| `slides/` | slides as presented: `.pptx` (source, with speaker notes) and `.pdf` |
| `code/` | mini experiment and live demo |

Baseline: plain DQN (= SASR with λ = 0). Environment: `MountainCar-v0` with sparse reward
(1 at the goal, else 0, 200 steps per episode). Hyperparameters as in the paper:
λ = 0.6, h = 0.2, M = 1000, φ = 0.1. The range of f, not reported in the paper, is [-1, 0].

## 1. Setup (about 5 min, CPU only)

Requires **Python 3.11**. Package versions are pinned in `code/requirements.txt`
(gymnasium, numpy, torch, matplotlib, scipy, streamlit).

```bash
cd code
python -m venv .venv
.venv\Scripts\activate            # Windows   |   source .venv/bin/activate   (macOS/Linux)
pip install -r requirements.txt
```

All commands below are run in `code/` with the environment active.

**Windows:** unzip to a short path (e.g. `C:\sasr`). torch contains very long file names, and
in deep folders `pip install` can fail with `WinError 206` (path longer than 260 characters).

## 2. Live demo

Windows: double-click `code/start_demo.bat`. macOS/Linux: `bash start_demo.sh`.
Both create `.venv` on the first start and open http://localhost:8501.
Manually: `streamlit run app.py`.

Controls: episodes seen, retention rate φ, kernel bandwidth h, sampling seed (new Beta draw),
reward weight λ (λ = 0 is plain DQN). Each change takes about 4 s.

**What is precomputed:** only the agent's trajectories (`demo_data/trajectories_seed0.npz`, one
DQN+SASR training run, seed 0, 50k steps, recorded with h = 0.2, φ = 0.1, λ = 0.6). The counts
N_S and N_F, the Beta distributions and the sampled shaped reward are computed live from them.
Re-create the file: `python record_trajectories.py --seed 0 --steps 50000` (about 7 min).

## 3. Training and results

The training results shown on the slides are precomputed in `results/` (one `.npz` per seed;
training logs and statistics in `logs/`), because training all runs takes several hours.

**Note:** the scripts write to the same folders, so running them overwrites the precomputed files
in `results/`, `logs/` and `demo_data/`. Copy the `code/` folder first to keep the originals.
The runs are bit-identical on the machine that produced them; on other hardware single seeds
can differ slightly.

**Everything in one command** (on Windows in Git Bash, several hours):

```bash
bash run_all.sh
```

It runs the four experiment scripts below one after the other, then the statistics
(`logs/stats_*.txt`), the demo data and the slide figures. Each script contains the exact commands
of one experiment and also writes plots to `figures/`:

| Script | Experiment (10 seeds, 100k steps each) | Output | Runtime (5 parallel workers) |
|---|---|---|---|
| `run_main.sh`, then `run_main_seeds5-9.sh` | DQN, DQN+SASR, DQN+SASR with f ∈ [0, 1] (seeds 0-4, then 5-9) | `results/main_100k/` | about 30 min each |
| `run_control.sh` | constant per-step penalty -0.3 / -0.6 instead of SASR | `results/control_100k/` | about 20 min |
| `run_ablation.sh` | SASR without Beta sampling; λ = 0.2 and 1.0 | `results/ablation_100k/` | about 1 h |

Single runs by hand, e.g. DQN+SASR with all 10 seeds:
`python train.py --algo sasr --seeds 0 1 2 3 4 5 6 7 8 9 --workers 5 --steps 100000`
(`python train.py --help` lists all options). One seed of 100k steps takes about 7.5 min (DQN)
or about 14 min (SASR) on a laptop CPU.

Statistics over the seeds (bootstrap CI, Mann-Whitney U), a few seconds, no training needed:

```bash
python stats.py --ref results/main_100k:sasr:SASR --runs results/main_100k:dqn:DQN
```

Slide figures from the results, about 10 s:
`python presentation/make_figures.py && python presentation/make_figures_v2.py`
(writes to `presentation/figures/` and `presentation/figures_v2/`). These scripts, `plot.py` and
the `run_*.sh` scripts create more figures than the slides use; the slides show only some of them.

## 4. Files

| File | Content |
|---|---|
| `sasr.py` | SASR: Random Fourier Features, success/failure counts, Beta sampling, shaped reward (paper Sec. 4, Alg. 1) |
| `dqn.py` | plain DQN: Q-network, replay buffer, target network |
| `train.py` | training loop, evaluation, logging |
| `train_control.py` | control run: constant penalty instead of SASR |
| `stats.py` | metrics per seed and statistical tests |
| `plot.py`, `plot_compare.py` | learning curves and state maps |
| `app.py` | live demo (Streamlit) |
| `record_trajectories.py` | records the trajectories for the demo |
| `run_all.sh` | reproduces everything in one go |
| `run_main.sh`, `run_main_seeds5-9.sh`, `run_control.sh`, `run_ablation.sh` | exact commands of one experiment each |
| `presentation/make_figures*.py` | figures used on the slides |