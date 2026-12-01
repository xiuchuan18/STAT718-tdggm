"""Synthetic Data-Generating Process (DGP) for TDGGM simulation studies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .operators import BlockStructure, build_block_structure, build_template


@dataclass
class TDGGMTruth:
    """Ground-truth TDGGM precision matrix and its exact decomposition."""

    P_true: np.ndarray
    Sigma_true: np.ndarray
    T_true: np.ndarray
    B_true: np.ndarray
    d_true: np.ndarray
    Delta_true: np.ndarray
    g: np.ndarray
    struct: BlockStructure


def generate_tdggm_precision(
    p: int,
    K: int,
    *,
    within_val: float = -0.15,
    cross_val: float = 0.12,
    cross_density: float = 0.35,
    dev_mag: float = 0.30,
    dev_pairs_per_block: int = 1,
    min_eig: float = 1.0,
    seed: int = 42,
) -> TDGGMTruth:
    """Generate a well-conditioned SPD ground-truth TDGGM precision matrix P* = T* + Delta*.

    To ensure Delta* is both genuinely sparse and strictly in C(Z) (zero block sums),
    sparse deviations are placed in balanced (+dev_mag, -dev_mag) pairs within
    selected blocks.
    """
    rng = np.random.default_rng(seed)

    # Balanced cluster assignment with n_k >= 2
    g = np.array([i * K // p for i in range(p)], dtype=int)
    struct = build_block_structure(g)

    # 1. Construct symmetric cluster connectivity matrix B*
    B_true = np.zeros((K, K), dtype=float)
    for k in range(K):
        # Slight cluster-to-cluster variation around within_val
        B_true[k, k] = within_val * (0.85 + 0.3 * rng.random())

    cross_pairs = [(k, l) for k in range(K) for l in range(k + 1, K)]
    n_active_cross = max(1, int(round(cross_density * len(cross_pairs))))
    active_idx = rng.choice(len(cross_pairs), size=n_active_cross, replace=False)
    for idx in active_idx:
        k, l = cross_pairs[idx]
        sign = rng.choice([-1.0, 1.0])
        val = sign * cross_val * (0.85 + 0.3 * rng.random())
        B_true[k, l] = val
        B_true[l, k] = val

    # 2. Construct exact sparse block-centered deviation Delta* in C(Z)
    Delta_true = np.zeros((p, p), dtype=float)
    for _, _, rows, cols in struct.block_pairs:
        N = len(rows)
        n_pairs = min(dev_pairs_per_block, N // 2)
        if n_pairs <= 0:
            continue
        chosen = rng.choice(N, size=2 * n_pairs, replace=False)
        for m_idx in range(n_pairs):
            pos_idx = chosen[2 * m_idx]
            neg_idx = chosen[2 * m_idx + 1]
            mag = dev_mag * (0.85 + 0.3 * rng.random())
            r1, c1 = rows[pos_idx], cols[pos_idx]
            r2, c2 = rows[neg_idx], cols[neg_idx]
            Delta_true[r1, c1] = mag
            Delta_true[c1, r1] = mag
            Delta_true[r2, c2] = -mag
            Delta_true[c2, r2] = -mag

    # 3. Choose free diagonal d* so P* = T* + Delta* has lambda_min >= min_eig
    d_base = np.zeros(p, dtype=float)
    T_off = build_template(B_true, d_base, struct)
    P_off = T_off + Delta_true
    lam_min_off = float(np.linalg.eigvalsh(P_off)[0])
    # Add heterogeneous diagonal shifts > 0
    diag_jitter = rng.uniform(0.0, 0.3, size=p)
    d_true = (-lam_min_off + min_eig) + diag_jitter

    T_true = build_template(B_true, d_true, struct)
    P_true = 0.5 * ((T_true + Delta_true) + (T_true + Delta_true).T)
    Sigma_true = np.linalg.inv(P_true)
    Sigma_true = 0.5 * (Sigma_true + Sigma_true.T)

    return TDGGMTruth(
        P_true=P_true,
        Sigma_true=Sigma_true,
        T_true=T_true,
        B_true=B_true,
        d_true=d_true,
        Delta_true=Delta_true,
        g=g,
        struct=struct,
    )


def sample_gaussian_data(
    Sigma_true: np.ndarray,
    n: int,
    rng: Optional[np.random.Generator] = None,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample n i.i.d. draws from N(0, Sigma_true), mean-center, and return (X, S)."""
    if rng is None:
        rng = np.random.default_rng(seed)
    p = Sigma_true.shape[0]
    X = rng.multivariate_normal(np.zeros(p), Sigma_true, size=n)
    X = X - X.mean(axis=0, keepdims=True)
    S = (X.T @ X) / float(n)
    S = 0.5 * (S + S.T)
    return X, S
