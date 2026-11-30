# Reward Shaping for Stability in Nonlinear Dynamical Systems

Code, data, and manuscript for an empirical study of Lyapunov-aligned reward
functions for reinforcement learning on a triple inverted pendulum.

Four reward formulations are compared under identical PPO hyperparameters:
dense distance, energy-based (Lyapunov-aligned), sparse binary, and a
shaped-sparse curriculum. The paper introduces the **Lyapunov Satisfaction
Rate (LSR)**, a reward-agnostic post-hoc metric measuring the fraction of
timesteps on which a trained policy satisfies `dV/dt < 0` for the system's
mechanical energy.

## Contents

| Path | What it is |
|---|---|
| `manuscript/` | Paper (docx + pdf) and the plain-text title/abstract/keywords |
| `code/` | PPO implementation, four reward functions, metrics, baselines (LQR, SAC), experiment runners |
| `results/` | 20 per-seed run CSVs, 4 combined condition CSVs, and the paper figures |

## Experiment scale

4 reward conditions x 5 seeds = **20 runs**, 500,000 environment steps each.
All hyperparameters held constant across conditions; the reward signal is the
only experimental variable.

## Reproducing

```bash
cd code
pip install -r requirements.txt
python run_all_experiments.py     # trains all conditions and seeds
python generate_figures.py        # rebuilds results/figures
```

## Key results

| Reward | Angle var. (x1e-4 rad^2) | LSR (mean +/- std) |
|---|---|---|
| Energy (Lyapunov-aligned) | 2.88 +/- 0.29 | 0.515 +/- 0.014 |
| Distance | 2.84 +/- 0.39 | 0.505 +/- 0.006 |
| Sparse | 12.65 +/- 2.57 | 0.506 +/- 0.002 |
| Shaped sparse | 14.60 +/- 3.79 | 0.502 +/- 0.002 |
