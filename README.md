# Langevin, MMD and Sinkhorn training of entropic mean-field Neural ODEs

[![Python](https://img.shields.io/badge/python-3.9%2B-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c?logo=pytorch)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2507.08486-b31b1b.svg)](https://arxiv.org/abs/2507.08486)
[![CI](https://github.com/dantor03/mfnode-langevin-baselines/actions/workflows/ci.yml/badge.svg)](https://github.com/dantor03/mfnode-langevin-baselines/actions/workflows/ci.yml)

Code by **Daniel Torres González** (ICMAT–CSIC, JAE Intro fellowship, 2026).

**In one paragraph.** Daudin and Delarue (2025) model a continuum-depth ResNet as a
mean-field control problem: the network parameters are a probability distribution ν,
and an entropic penalty makes the optimal ν\* a Gibbs measure. This repository
implements the particle version of that model (M = 64 neurons) in PyTorch and asks
a practical question: **how should the entropic regularization be imposed in
training?** It compares three answers on `make_moons`, `make_circles` and
California Housing:

| Method | What it does | Code |
| --- | --- | --- |
| **pSGLD** (preconditioned stochastic gradient Langevin dynamics) | Euler–Maruyama step of the Langevin SDE dθ = −∇J(θ) dt + √(2ε) dW, preconditioned with Adam's second moment: θ ← θ − η M ∇J + √(2ηεM) ξ | [`mfnode/train.py`](mfnode/train.py) |
| **MMD regularizer** | Adam without noise, plus the penalty ε·MMD²(particles, prior) (Gaussian kernel, median bandwidth) | [`mfnode/metrics.py`](mfnode/metrics.py) |
| **Sinkhorn regularizer** | Adam without noise, plus the debiased Sinkhorn divergence (log-domain entropic OT) between particles and prior | [`mfnode/metrics.py`](mfnode/metrics.py) |

## Main results

- **Classification (`make_moons`, ε = 0.01).** All three methods reach 100% accuracy,
  and the parameter distributions trained with MMD and Sinkhorn are within sampling
  noise of the pSGLD stationary distribution (MMD² ≤ 0.002 with M = 64). On this
  task the choice of regularizer does not matter.
- **Regression (California Housing projected to ℝ², ε = 0.01).** The three methods tie
  on the test set (R² between 0.19 and 0.20). MMD and Sinkhorn fit the training set
  better (R² ≈ 0.40 against 0.28) but do not generalize better.
- **Robustness to ε.** This is where the methods differ. pSGLD only learns for
  ε ≤ 0.01: its noise scales like √ε, so for ε ≥ 0.1 the test R² drops to about 0 and
  at ε = 5 training diverges. MMD and Sinkhorn stay between R² = 0.16 and 0.23 over
  the whole range ε ∈ [0.001, 5], even when the Sinkhorn term weighs eleven times the
  MSE.
- **What pSGLD samples.** The 64 final particles are a typical sample of pSGLD's own
  stationary distribution (MMD² ≈ 0 to its time average), which moves away from the
  prior (MMD² = 0.071), as expected when the data term matters.

![ε sweep on California Housing](figures/K_epsilon_sweep.png)

All numbers come from one seed and one train/test split, so differences of a few
hundredths of R² should not be read as a ranking. The full analysis, with every
table and the mathematical setup, is in [`docs/DOCUMENTACION.md`](docs/DOCUMENTACION.md)
(in Spanish).

## Model

dX_t/dt = (1/M) Σₘ tanh(a₁ᵐ · X_t + a₂ᵐ) a₀ᵐ on [0, 1], integrated with RK4 (10 steps),
directly in the input space ℝ² (no embedding). The loss is the terminal cost
(BCE for classification, MSE for regression) plus ε times the regularizer.

Samples of the prior ν^∞ ∝ exp(−ℓ(a)), with ℓ(a) = 0.05|a|⁴ + 0.5|a|², are drawn with
the unadjusted Langevin algorithm (ULA), also an Euler–Maruyama discretization.
Distributions are compared with MMD², per-coordinate Wasserstein-1 and Sinkhorn
divergences.

> S. Daudin, F. Delarue, *Genericity of Polyak–Łojasiewicz inequalities for entropic
> mean-field Neural ODEs*, [arXiv:2507.08486](https://arxiv.org/abs/2507.08486) (2025).

## Experiments

| | Question | Figure |
| --- | --- | --- |
| A | Does the flow transport the two moons to a linearly separable configuration? | `A_feature_evolution.png` |
| B | Effect of ε on convergence, decision boundaries and the velocity field | `B1`, `B2` |
| C | Does the PL inequality ‖∇J‖² ≥ 2μ(J − J\*) hold along training? (current run inconclusive: plain SGD had not converged after 700 epochs) | `C_pl_verification.png` |
| D, E | Genericity: is the minimizer stable across initialization and data seeds? | `D_genericity.png`, `E_parameter_robustness.png` |
| F | On `make_circles`, does ν\* inherit the SO(2) symmetry of the data? | `F_circles_parameter_distribution.png` |
| G | Empirical convergence J\*_N → J\*_∞ as the training set grows | `G_convergence_problem.png` |
| **H** | Does pSGLD actually sample from ν\*? (MMD² and W₁ between final particles, time-averaged ν̂\* and the prior) | `H_psgld_diagnostic.png` |
| **I** | Can the Langevin noise be replaced by an explicit MMD or Sinkhorn penalty? | `I_regularizer_comparison.png` |
| **J** | The same comparison on real data: California Housing regression (PCA to ℝ², train/test R²) | `J_california_regression.png` |
| **K** | ε sweep for the regression task, per method | `K_epsilon_sweep.png` |

Experiments H to K are the core of the comparison. All figures are in [`figures/`](figures/).

![Experiment J: California Housing regression](figures/J_california_regression.png)

![Experiment I: regularizer comparison on make_moons](figures/I_regularizer_comparison.png)

![Experiment H: pSGLD diagnostic](figures/H_psgld_diagnostic.png)

## Run

```bash
git clone https://github.com/dantor03/mfnode-langevin-baselines
cd mfnode-langevin-baselines
pip install -r requirements.txt

python -m mfnode --experiment H              # one experiment
python -m mfnode --experiment I --epochs 300 # override the number of epochs
python -m mfnode                             # all experiments (slow)
python -m mfnode --plot-only                 # redraw every figure from saved data, no training
pytest                                       # tests (a few minutes on a CPU)
```

Everything runs on a CPU. Each experiment saves the arrays behind its figure in
`figures/data/<X>.npz` and draws the figure from them (`mfnode/plotting/`), so
figures can be restyled and redrawn with `--plot-only` without training, and without
torch. Experiments J and K download California Housing through scikit-learn on
first use.

## Tests

The test suite runs on every push with GitHub Actions (ruff + pytest). It checks the
building blocks: MMD² and the Sinkhorn divergence vanish on identical samples and grow
with a shift, their gradients move the particles, ULA reproduces the moments of the
prior, and short Adam, pSGLD, MMD and Sinkhorn training runs decrease the loss. Every
figure is also drawn from synthetic data, and every experiment is run end to end with
tiny settings.

## Layout

```
mfnode/
  model.py        mean-field velocity field and RK4 Neural ODE
  train.py        Adam / pSGLD training loop, PL constant estimate
  metrics.py      MMD², Sinkhorn divergence, W₁, ULA prior sampler, pSGLD snapshots
  data.py         make_moons, make_circles
  experiments/    exp_a.py … exp_k.py: compute and save the results of each experiment
  plotting/       figures drawn from the saved arrays (style.py: one palette, light theme)
  main.py         command-line entry point
tests/            pytest suite
docs/             full write-up of the experiments and the mathematical setup (in Spanish)
figures/          figures produced by the experiments; data/ holds the arrays behind them
```

Docstrings are in English; inline comments, the experiment headers and the documents
in `docs/` are in Spanish.

The first exploratory version of experiments A–F is archived in
[daudin-delarue-moons](https://github.com/dantor03/daudin-delarue-moons).

## License

[MIT](LICENSE)
