"""Grouped Two-Block ADMM solver for the Fixed-Z TDGGM objective."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .operators import (
    BlockStructure,
    build_block_structure,
    build_template,
    compute_offdiag_block_means,
)
from .subproblems import soft_threshold, solve_delta_subproblem, update_P


@dataclass
class TDGGMResult:
    """Container for fitted TDGGM parameters, convergence diagnostics, and timings."""

    P: np.ndarray
    T: np.ndarray
    B: np.ndarray
    d: np.ndarray
    Delta: np.ndarray
    U: np.ndarray
    objective: float
    converged: bool
    n_iter: int
    r_prim: float
    r_dual: float
    rho_final: float
    time_total: float
    time_block1: float
    time_block2: float
    history: Dict[str, List[float]] = field(default_factory=dict)


def tdggm_objective(
    P: np.ndarray,
    B: np.ndarray,
    Delta: np.ndarray,
    S_alpha: np.ndarray,
    lam: float,
    lam_B: float,
) -> float:
    """Evaluate the penalized negative Gaussian log-likelihood (Eq. 6):
        -log det(P) + tr(S_alpha P) + lam * sum_{i<j} |Delta_ij| + lam_B * sum_{k<l} |B_kl|.
    """
    sign, logdet = np.linalg.slogdet(P)
    if sign <= 0:
        return float("inf")
    nll = -float(logdet) + float(np.sum(S_alpha * P))
    # Off-diagonal upper triangle sums
    p_pen_delta = lam * 0.5 * float(np.sum(np.abs(Delta)) - np.sum(np.abs(np.diag(Delta))))
    p_pen_B = lam_B * 0.5 * float(np.sum(np.abs(B)) - np.sum(np.abs(np.diag(B))))
    return nll + p_pen_delta + p_pen_B


def solve_tdggm_admm(
    S: np.ndarray,
    g: np.ndarray,
    lam: float,
    lam_B: float,
    *,
    alpha: float = 1e-4,
    rho: float = 1.0,
    max_iter: int = 2000,
    tol_prim: float = 1e-5,
    tol_dual: float = 1e-5,
    adaptive_rho: bool = True,
    mu: float = 10.0,
    tau: float = 2.0,
    spd_shift: bool = False,
    eps_spd: float = 1e-6,
    gamma_D: float = 0.0,
    pure_template: bool = False,
    track_history: bool = False,
    struct: Optional[BlockStructure] = None,
) -> TDGGMResult:
    """Algorithm 3: Fixed-Z Grouped Two-Block ADMM for TDGGM.

    Parameters
    ----------
    S : ndarray of shape (p, p)
        Sample covariance matrix (will be symmetrized and ridge-regularized by alpha * I).
    g : array-like of shape (p,)
        Fixed cluster assignment labels (each cluster size >= 2).
    lam : float
        L1 penalty weight on upper-triangular entries of Delta.
    lam_B : float
        L1 penalty weight on upper-triangular off-diagonal entries of B.
    alpha : float, default=1e-4
        Strict ridge regularization ensuring S_alpha = S + alpha * I > 0.
    rho : float, default=1.0
        Initial ADMM augmented Lagrangian penalty parameter.
    adaptive_rho : bool, default=True
        Enable Boyd et al. (2011) residual-balancing adaptive rho (Eq. 37).
        Set False (along with spd_shift=False, gamma_D=0.0) for the exact Theory version.
    pure_template : bool, default=False
        If True, constrains Delta = 0 identically (pure block-template baseline).
    track_history : bool, default=False
        If True, records per-iteration residuals, objective, rho, and min eigenvalues.
    """
    if alpha <= 0.0:
        raise ValueError("alpha must be strictly positive for saddle-point existence.")
    if rho <= 0.0:
        raise ValueError("rho must be strictly positive.")
    if lam < 0.0 or lam_B < 0.0:
        raise ValueError("Penalty weights lam and lam_B must be non-negative.")

    t_start = time.perf_counter()
    if struct is None:
        struct = build_block_structure(g)
    p, K = struct.p, struct.K

    S_sym = 0.5 * (S + S.T)
    S_alpha = S_sym + alpha * np.eye(p)

    # Initialization (Line 1 of Algorithm 3)
    P = np.linalg.inv(S_alpha)
    P = 0.5 * (P + P.T)
    B = np.zeros((K, K), dtype=float)
    d = np.ones(p, dtype=float)
    T = build_template(B, d, struct)
    Delta = np.zeros((p, p), dtype=float)
    U = np.zeros((p, p), dtype=float)

    rho_curr = float(rho)
    time_block1 = 0.0
    time_block2 = 0.0
    converged = False
    r_prim = float("inf")
    r_dual = float("inf")

    history: Dict[str, List[float]] = {}
    if track_history:
        history = {
            "r_prim": [],
            "r_dual": [],
            "objective": [],
            "rho": [],
            "eig_min_P": [],
            "eig_min_TD": [],
        }

    TD_prev = T + Delta
    n_iter = 0

    for t in range(max_iter):
        n_iter = t + 1

        # --- Block 1: P-update ---
        t1 = time.perf_counter()
        A = TD_prev - U
        P = update_P(A, S_alpha, rho_curr)
        time_block1 += time.perf_counter() - t1

        # --- Block 2: Grouped (B, d, Delta)-update ---
        t2 = time.perf_counter()
        R = P + U

        # (1) Diagonal update
        d = np.diag(R).copy()
        if gamma_D > 0.0:
            for k in range(K):
                idx_k = struct.groups[k]
                mean_k = float(np.mean(d[idx_k]))
                d[idx_k] = (d[idx_k] + gamma_D * mean_k) / (1.0 + gamma_D)

        # (2) Block connectivity B update (Eq. 17-18)
        R_bar = compute_offdiag_block_means(R, struct)
        B = np.zeros((K, K), dtype=float)
        for k in range(K):
            B[k, k] = R_bar[k, k]
            nk = struct.sizes[k]
            for l in range(k + 1, K):
                nl = struct.sizes[l]
                thresh = lam_B / (2.0 * rho_curr * nk * nl)
                val = float(soft_threshold(R_bar[k, l], thresh))
                B[k, l] = val
                B[l, k] = val

        T = build_template(B, d, struct)

        # Optional implementation-only SPD shift for T (Eq. 36)
        if spd_shift:
            lam_min_T = float(np.linalg.eigvalsh(T)[0])
            if lam_min_T < eps_spd:
                shift = eps_spd - lam_min_T
                d = d + shift
                np.fill_diagonal(T, d)

        # (3) Sparse deviation Delta update (Eq. 19-20, Algorithm 2)
        if pure_template:
            Delta.fill(0.0)
        else:
            M = R - T
            np.fill_diagonal(M, 0.0)
            Delta = solve_delta_subproblem(M, lam, rho_curr, struct)

        time_block2 += time.perf_counter() - t2

        # --- Dual update & residuals ---
        TD_curr = T + Delta
        diff_prim = P - TD_curr
        U = U + diff_prim

        r_prim = float(np.linalg.norm(diff_prim, ord="fro"))
        r_dual = float(rho_curr * np.linalg.norm(TD_curr - TD_prev, ord="fro"))
        TD_prev = TD_curr

        if track_history:
            history["r_prim"].append(r_prim)
            history["r_dual"].append(r_dual)
            history["objective"].append(
                tdggm_objective(P, B, Delta, S_alpha, lam, lam_B)
            )
            history["rho"].append(rho_curr)
            history["eig_min_P"].append(float(np.linalg.eigvalsh(P)[0]))
            history["eig_min_TD"].append(float(np.linalg.eigvalsh(TD_curr)[0]))

        if r_prim < tol_prim and r_dual < tol_dual:
            converged = True
            break

        # Optional adaptive rho (Eq. 37)
        if adaptive_rho:
            if r_prim > mu * r_dual:
                rho_curr *= tau
                U = U / tau
            elif r_dual > mu * r_prim:
                rho_curr /= tau
                U = U * tau

    obj_val = tdggm_objective(P, B, Delta, S_alpha, lam, lam_B)
    time_total = time.perf_counter() - t_start

    return TDGGMResult(
        P=P,
        T=T,
        B=B,
        d=d,
        Delta=Delta,
        U=U,
        objective=obj_val,
        converged=converged,
        n_iter=n_iter,
        r_prim=r_prim,
        r_dual=r_dual,
        rho_final=rho_curr,
        time_total=time_total,
        time_block1=time_block1,
        time_block2=time_block2,
        history=history,
    )
