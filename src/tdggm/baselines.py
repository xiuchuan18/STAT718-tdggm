"""Reference CVXPY solver and statistical baselines for TDGGM experiments."""

from __future__ import annotations

import time
import warnings
from typing import Dict, Optional

import cvxpy as cp
import numpy as np
from sklearn.covariance import graphical_lasso
from sklearn.exceptions import ConvergenceWarning

from .admm import TDGGMResult, solve_tdggm_admm, tdggm_objective
from .operators import BlockStructure, build_block_structure, build_template


def solve_tdggm_cvxpy(
    S: np.ndarray,
    g: np.ndarray,
    lam: float,
    lam_B: float,
    *,
    alpha: float = 1e-4,
    solver: Optional[str] = None,
    eps: float = 1e-7,
) -> Dict[str, object]:
    """Solve the exact Fixed-Z TDGGM convex problem (Eq. 6) via CVXPY as a gold-standard reference."""
    t_start = time.perf_counter()
    struct = build_block_structure(g)
    p, K = struct.p, struct.K
    S_alpha = 0.5 * (S + S.T) + alpha * np.eye(p)

    # Decision variables
    B_var = cp.Variable((K, K), symmetric=True)
    d_var = cp.Variable(p)
    Delta_var = cp.Variable((p, p), symmetric=True)

    # Build template expression T(Z, B, d) linearly via indicator matrix Z
    Z = np.zeros((p, K), dtype=float)
    Z[np.arange(p), struct.g] = 1.0
    Z_B_Z = Z @ B_var @ Z.T
    # Replace diagonal of Z B Z^T with d_var
    T_expr = Z_B_Z - cp.diag(cp.diag(Z_B_Z)) + cp.diag(d_var)
    P_expr = T_expr + Delta_var

    # Constraints: Delta in C(Z)
    constraints = [cp.diag(Delta_var) == 0]
    for _, _, rows, cols in struct.block_pairs:
        constraints.append(cp.sum(Delta_var[rows, cols]) == 0)

    # Objective: -log det(P) + tr(S_alpha P) + lam * sum_{i<j}|Delta_ij| + lam_B * sum_{k<l}|B_kl|
    iu_p, ju_p = np.triu_indices(p, k=1)
    iu_K, ju_K = np.triu_indices(K, k=1)
    obj_expr = (
        -cp.log_det(P_expr)
        + cp.trace(S_alpha @ P_expr)
        + lam * cp.norm1(Delta_var[iu_p, ju_p])
        + lam_B * cp.norm1(B_var[iu_K, ju_K])
    )

    prob = cp.Problem(cp.Minimize(obj_expr), constraints)
    solve_kwargs = {}
    if solver is None:
        if "CLARABEL" in cp.installed_solvers():
            solver = "CLARABEL"
            solve_kwargs = {"tol_gap_abs": eps, "tol_gap_rel": eps, "tol_feas": eps}
        else:
            solver = "SCS"
            solve_kwargs = {"eps": eps, "max_iters": 10000}
    elif solver == "CLARABEL":
        solve_kwargs = {"tol_gap_abs": eps, "tol_gap_rel": eps, "tol_feas": eps}
    elif solver == "SCS":
        solve_kwargs = {"eps": eps, "max_iters": 10000}

    prob.solve(solver=solver, **solve_kwargs)
    elapsed = time.perf_counter() - t_start

    B_val = np.asarray(B_var.value, dtype=float)
    d_val = np.asarray(d_var.value, dtype=float)
    Delta_val = np.asarray(Delta_var.value, dtype=float)
    B_val = 0.5 * (B_val + B_val.T)
    Delta_val = 0.5 * (Delta_val + Delta_val.T)
    np.fill_diagonal(Delta_val, 0.0)
    T_val = build_template(B_val, d_val, struct)
    P_val = 0.5 * ((T_val + Delta_val) + (T_val + Delta_val).T)

    return {
        "P": P_val,
        "T": T_val,
        "B": B_val,
        "d": d_val,
        "Delta": Delta_val,
        "objective": tdggm_objective(P_val, B_val, Delta_val, S_alpha, lam, lam_B),
        "cvxpy_status": prob.status,
        "solver": solver,
        "time_total": elapsed,
    }


def solve_pure_template(
    S: np.ndarray,
    g: np.ndarray,
    lam_B: float,
    *,
    alpha: float = 1e-4,
    **admm_kwargs,
) -> TDGGMResult:
    """Pure block-template baseline (Delta = 0 identically)."""
    return solve_tdggm_admm(
        S, g, lam=0.0, lam_B=lam_B, alpha=alpha, pure_template=True, **admm_kwargs
    )


def solve_glasso_baseline(
    S: np.ndarray,
    lam_gl: float,
    *,
    alpha: float = 1e-4,
    max_iter: int = 2000,
    tol: float = 1e-4,
) -> np.ndarray:
    """Graphical Lasso baseline using scikit-learn's coordinate-descent solver."""
    p = S.shape[0]
    S_alpha = 0.5 * (S + S.T) + alpha * np.eye(p)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        _, P_hat = graphical_lasso(
            S_alpha, alpha=lam_gl, mode="cd", tol=tol, max_iter=max_iter
        )
    P_hat = 0.5 * (P_hat + P_hat.T)
    return P_hat


def solve_ridge_inverse(S: np.ndarray, alpha: float = 1e-4) -> np.ndarray:
    """Ridge-regularized sample precision matrix S_alpha^{-1}."""
    p = S.shape[0]
    S_alpha = 0.5 * (S + S.T) + alpha * np.eye(p)
    P_hat = np.linalg.inv(S_alpha)
    return 0.5 * (P_hat + P_hat.T)
