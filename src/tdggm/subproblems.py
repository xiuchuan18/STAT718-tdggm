"""Exact subproblem solvers for Block 1 (P-update) and Block 2 (B, d, Delta-update)."""

from __future__ import annotations

import numpy as np

from .operators import BlockStructure


def soft_threshold(x: np.ndarray | float, tau: float) -> np.ndarray | float:
    """Elementwise soft-thresholding operator S_tau(x) = sign(x) * max(|x| - tau, 0)."""
    if tau <= 0.0:
        return x
    return np.sign(x) * np.maximum(np.abs(x) - tau, 0.0)


def update_P(A: np.ndarray, S_alpha: np.ndarray, rho: float) -> np.ndarray:
    """Block 1 exact spectral update (Eq. 14-15):
        argmin_{P > 0} { -log det P + tr(S_alpha P) + (rho / 2) ||P - A||_F^2 }.

    Uses the cancellation-free form for negative eigenvalues eta_i < 0:
        xi_i = 2 / (-eta_i + sqrt(eta_i^2 + 4 * rho)).
    """
    H = rho * A - S_alpha
    H = 0.5 * (H + H.T)
    eta, V = np.linalg.eigh(H)
    root = np.sqrt(eta * eta + 4.0 * rho)
    xi = np.where(eta >= 0.0, (eta + root) / (2.0 * rho), 2.0 / (-eta + root))
    P = (V * xi) @ V.T
    P = 0.5 * (P + P.T)
    return P


def solve_zero_sum_lasso_1d(m: np.ndarray, lam: float, rho: float) -> np.ndarray:
    """Exact O(N log N) solver for the zero-sum constrained LASSO subproblem (Proposition 3):
        min_{c in R^N, 1^T c = 0}  lam * ||c||_1 + rho * ||c - m||_2^2.

    The unique minimizer is c_r^* = S_{tau}(m_r - u^*), where tau = lam / (2 * rho)
    and u^* is any root of g(u) = sum_r S_{tau}(m_r - u) = 0.

    Handles ties (duplicate breakpoints) and flat zero-regions exactly by aggregating
    slope changes over unique sorted breakpoints.
    """
    m = np.asarray(m, dtype=float)
    N = m.shape[0]
    if N == 0:
        return np.empty(0, dtype=float)
    if N == 1:
        return np.zeros(1, dtype=float)

    tau = lam / (2.0 * rho)
    if tau <= 0.0:
        return m - np.mean(m)

    # Breakpoints: L_r = m_r - tau (slope changes -1 -> 0, delta = +1)
    #              R_r = m_r + tau (slope changes  0 -> -1, delta = -1)
    bp_vals = np.concatenate([m - tau, m + tau])
    bp_deltas = np.empty(2 * N, dtype=float)
    bp_deltas[:N] = 1.0
    bp_deltas[N:] = -1.0

    order = np.argsort(bp_vals, kind="mergesort")
    sorted_vals = bp_vals[order]
    sorted_deltas = bp_deltas[order]

    # Group duplicate breakpoints so ties are never double-counted
    is_new = np.empty(2 * N, dtype=bool)
    is_new[0] = True
    is_new[1:] = sorted_vals[1:] != sorted_vals[:-1]
    change_idx = np.flatnonzero(is_new)

    uniq_vals = sorted_vals[change_idx]
    uniq_deltas = np.add.reduceat(sorted_deltas, change_idx)

    # Evaluate g at the leftmost breakpoint u_0 = min_r (m_r - tau)
    u0 = uniq_vals[0]
    g_curr = float(np.sum(soft_threshold(m - u0, tau)))

    if g_curr <= 0.0:
        u_star = u0
    else:
        # Slope in (u_0, u_1)
        slope = -float(N) + uniq_deltas[0]
        u_star = uniq_vals[-1]
        for idx in range(len(uniq_vals) - 1):
            du = uniq_vals[idx + 1] - uniq_vals[idx]
            g_next = g_curr + slope * du
            if g_next <= 0.0:
                if slope != 0.0:
                    u_star = uniq_vals[idx] - g_curr / slope
                else:
                    u_star = uniq_vals[idx]
                break
            g_curr = g_next
            slope += uniq_deltas[idx + 1]

    c_star = soft_threshold(m - u_star, tau)
    return c_star


def solve_delta_subproblem(
    M: np.ndarray, lam: float, rho: float, struct: BlockStructure
) -> np.ndarray:
    """Algorithm 2: Block-wise exact constrained LASSO for Delta^{(t+1)} (Eq. 20)."""
    M_sym = 0.5 * (M + M.T)
    Delta = np.zeros((struct.p, struct.p), dtype=float)
    for _, _, rows, cols in struct.block_pairs:
        m_vec = M_sym[rows, cols]
        c_star = solve_zero_sum_lasso_1d(m_vec, lam, rho)
        Delta[rows, cols] = c_star
        Delta[cols, rows] = c_star
    np.fill_diagonal(Delta, 0.0)
    return Delta
