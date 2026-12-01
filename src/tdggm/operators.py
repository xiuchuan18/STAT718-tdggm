"""Linear operators and orthogonal projections for TDGGM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass(frozen=True)
class BlockStructure:
    """Precomputed index structures for a fixed group assignment g."""

    p: int
    K: int
    g: np.ndarray  # shape (p,), 0-indexed integers in {0, ..., K-1}
    groups: List[np.ndarray]  # groups[k] = sorted indices in cluster k
    sizes: np.ndarray  # shape (K,), n_k = |G_k|
    # List of (k, l, rows, cols) for all k <= l representing upper-pair sets I_{kl}
    block_pairs: List[Tuple[int, int, np.ndarray, np.ndarray]]


def build_block_structure(g: np.ndarray) -> BlockStructure:
    """Validate group labels and precompute block index structures.

    Parameters
    ----------
    g : array-like of shape (p,)
        Cluster labels for each variable. Converted to contiguous 0-indexed labels
        in {0, ..., K-1}. Every cluster must have size n_k >= 2.
    """
    g_arr = np.asarray(g)
    if g_arr.ndim != 1:
        raise ValueError(f"Group assignment g must be 1D, got shape {g_arr.shape}.")
    p = g_arr.shape[0]
    unique_labels, g_norm = np.unique(g_arr, return_inverse=True)
    K = len(unique_labels)
    groups = [np.where(g_norm == k)[0] for k in range(K)]
    sizes = np.array([len(idx) for idx in groups], dtype=int)
    if np.any(sizes < 2):
        raise ValueError(
            f"All clusters must satisfy n_k >= 2 for identifiability; got sizes {sizes.tolist()}."
        )

    block_pairs: List[Tuple[int, int, np.ndarray, np.ndarray]] = []
    for k in range(K):
        idx_k = groups[k]
        # Within-cluster: I_{kk} = {(i, j) : i < j, i, j in G_k}
        iu, ju = np.triu_indices(len(idx_k), k=1)
        block_pairs.append((k, k, idx_k[iu], idx_k[ju]))
        # Cross-cluster: I_{kl} = {(i, j) : i in G_k, j in G_l} for k < l
        for l in range(k + 1, K):
            idx_l = groups[l]
            rr, cc = np.meshgrid(idx_k, idx_l, indexing="ij")
            block_pairs.append((k, l, rr.ravel(), cc.ravel()))

    return BlockStructure(
        p=p, K=K, g=g_norm, groups=groups, sizes=sizes, block_pairs=block_pairs
    )


def build_template(B: np.ndarray, d: np.ndarray, struct: BlockStructure) -> np.ndarray:
    """Construct block template T(Z, B, d) with T_ii = d_i and T_ij = B_{g(i), g(j)}."""
    B_sym = 0.5 * (B + B.T)
    T = B_sym[np.ix_(struct.g, struct.g)].copy()
    np.fill_diagonal(T, d)
    return T


def compute_offdiag_block_means(R: np.ndarray, struct: BlockStructure) -> np.ndarray:
    """Compute symmetric K x K matrix of off-diagonal block means R_bar_{kl}."""
    R_sym = 0.5 * (R + R.T)
    K = struct.K
    R_bar = np.zeros((K, K), dtype=float)
    for k, l, rows, cols in struct.block_pairs:
        mean_val = float(np.mean(R_sym[rows, cols]))
        R_bar[k, l] = mean_val
        R_bar[l, k] = mean_val
    return R_bar


def proj_H_Z(V: np.ndarray, struct: BlockStructure) -> np.ndarray:
    """Orthogonal (Frobenius) projection onto the block-constant off-diagonal subspace H_Z."""
    R_bar = compute_offdiag_block_means(V, struct)
    H = R_bar[np.ix_(struct.g, struct.g)].copy()
    np.fill_diagonal(H, 0.0)
    return H


def proj_C_Z(V: np.ndarray, struct: BlockStructure) -> np.ndarray:
    """Algorithm 1: Orthogonal (Frobenius) projection onto the block-centered subspace C(Z)."""
    V_off = 0.5 * (V + V.T)
    np.fill_diagonal(V_off, 0.0)
    H = proj_H_Z(V_off, struct)
    Delta = V_off - H
    Delta = 0.5 * (Delta + Delta.T)
    np.fill_diagonal(Delta, 0.0)
    return Delta


def check_C_Z_feasibility(Delta: np.ndarray, struct: BlockStructure) -> dict:
    """Check symmetry, zero diagonal, and block zero-sum constraints for Delta in C(Z)."""
    sym_err = float(np.max(np.abs(Delta - Delta.T)))
    diag_err = float(np.max(np.abs(np.diag(Delta))))
    max_block_sum = 0.0
    for _, _, rows, cols in struct.block_pairs:
        s = abs(float(np.sum(Delta[rows, cols])))
        if s > max_block_sum:
            max_block_sum = s
    return {
        "symmetry_error": sym_err,
        "diagonal_error": diag_err,
        "max_block_sum_error": max_block_sum,
    }
