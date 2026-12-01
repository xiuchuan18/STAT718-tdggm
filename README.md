# Grouped Two-Block ADMM for Template-Deviation Gaussian Graphical Models (TDGGM)

Reproducible code, numerical experiments, tables, and figures for the **STAT 718 (Advanced Computational Statistics)** final project by Xiuchuan Liu.

## Overview

Given a known variable grouping $\mathbf{Z} \in \{0,1\}^{p \times K}$ (with cluster sizes $n_k \ge 2$), the Template-Deviation Gaussian Graphical Model (TDGGM) decomposes the precision matrix as
$$\mathbf{P} = \mathbf{T}(\mathbf{Z}, \mathbf{B}, \mathbf{d}) + \mathbf{\Delta}, \qquad \mathbf{P} \succ \mathbf{0}, \qquad \mathbf{\Delta} \in \mathcal{C}(\mathbf{Z}),$$
where $\mathbf{T}(\mathbf{Z}, \mathbf{B}, \mathbf{d})$ is a block-constant off-diagonal template with free diagonal $\mathbf{d}$, and $\mathbf{\Delta}$ is a sparse, block-centered deviation matrix satisfying $\Delta_{ii} = 0$ and zero off-diagonal block sums.

This repository implements the **Fixed-$\mathbf{Z}$ Grouped Two-Block ADMM** solver:
- **Block 1 ($\mathbf{P}$-update)**: Exact cancellation-free spectral update guaranteeing $\mathbf{P}^{(t)} \succ \mathbf{0}$ unconditionally.
- **Block 2 ($(\mathbf{B}, \mathbf{d}, \mathbf{\Delta})$-update)**: Exact joint minimization via orthogonal subspace decomposition ($\mathcal{S}_{\mathrm{off}}^{p\times p} = \mathcal{H}_{\mathbf{Z}} \oplus \mathcal{C}(\mathbf{Z})$) and an exact $O(N \log N)$ breakpoint-sweep solver for each block-pair zero-sum constrained LASSO subproblem.
- **Convergence & Practical Acceleration**: Supports both the exact theoretical version (fixed $\rho > 0$) and Boyd et al. (2011) residual-balancing adaptive $\rho$.

## Repository Structure

```text
tdggm_project/
├── README.md
├── requirements.txt
├── src/
│   └── tdggm/
│       ├── __init__.py
│       ├── operators.py      # Block structure, template builder, orthogonal projections
│       ├── subproblems.py    # Block 1 spectral update & Block 2 exact O(N log N) LASSO
│       ├── admm.py           # Algorithm 3: Fixed-Z Grouped Two-Block ADMM solver
│       ├── baselines.py      # CVXPY (Clarabel) reference, GLasso, pure template, ridge inverse
│       ├── dgp.py            # Synthetic TDGGM data-generating process
│       └── metrics.py        # Frobenius, spectral, Stein's loss, NLL, EBIC, PR-AUC, F1
├── experiments/
│   ├── run_all.py            # Master script to reproduce all tables and figures
│   ├── exp1_algorithmic.py   # Exp 1: CVXPY verification, convergence, PD trajectory, scalability
│   ├── exp2_statistical.py   # Exp 2: Statistical comparison (30 reps), heatmaps, lambda path
│   └── exp3_limitations.py   # Exp 3: Stress test (30 reps): misspecified Z & high-dim (n < p)
└── results/
    ├── tables/               # CSV tables for main text and supplement
    └── figures/              # Publication-ready PDF and 300 DPI PNG figures
```

## Quick Start

1. **Install dependencies** (Python 3.10+ recommended):
   ```bash
   pip install -r requirements.txt
   ```

2. **Reproduce all experiments, tables, and figures**:
   ```bash
   cd experiments
   python3 run_all.py
   ```
   Or run individual experiments:
   ```bash
   python3 experiments/exp1_algorithmic.py
   python3 experiments/exp2_statistical.py
   python3 experiments/exp3_limitations.py
   ```

3. **Minimal API usage**:
   ```python
   import sys
   sys.path.insert(0, "src")
   from tdggm import generate_tdggm_precision, sample_gaussian_data, solve_tdggm_admm

   truth = generate_tdggm_precision(p=40, K=4, seed=42)
   _, S = sample_gaussian_data(truth.Sigma_true, n=300, seed=43)
   res = solve_tdggm_admm(S, truth.g, lam=0.10, lam_B=0.15, alpha=1e-4, adaptive_rho=True)
   print(f"Converged={res.converged}, iters={res.n_iter}, obj={res.objective:.4f}")
   ```

## Reproducibility Notes

- All random seeds are fixed inside each experiment script (`np.random.default_rng`), ensuring exact reproducibility of all CSV tables in `results/tables/` and figures in `results/figures/`.
- `exp1_algorithmic.py` uses `CVXPY` with the `CLARABEL` solver as the exact convex reference for $p \in \{20, 40, 60\}$.
