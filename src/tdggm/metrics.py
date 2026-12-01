"""Evaluation metrics for precision estimation and deviation support recovery."""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import average_precision_score


def relative_frobenius_error(P_hat: np.ndarray, P_true: np.ndarray) -> float:
    """||P_hat - P_true||_F / ||P_true||_F."""
    return float(
        np.linalg.norm(P_hat - P_true, ord="fro") / np.linalg.norm(P_true, ord="fro")
    )


def spectral_norm_error(P_hat: np.ndarray, P_true: np.ndarray) -> float:
    """||P_hat - P_true||_2 (largest singular value)."""
    return float(np.linalg.norm(P_hat - P_true, ord=2))


def steins_loss(P_hat: np.ndarray, Sigma_true: np.ndarray) -> float:
    """Stein's loss (2 * KL divergence): tr(Sigma_true P_hat) - log det(Sigma_true P_hat) - p."""
    p = P_hat.shape[0]
    M = Sigma_true @ P_hat
    sign, logdet = np.linalg.slogdet(M)
    if sign <= 0:
        return float("inf")
    return float(np.trace(M) - logdet - p)


def gaussian_nll(P_hat: np.ndarray, S_val: np.ndarray) -> float:
    """Validation negative Gaussian log-likelihood: -log det(P_hat) + tr(S_val P_hat)."""
    sign, logdet = np.linalg.slogdet(P_hat)
    if sign <= 0:
        return float("inf")
    return float(-logdet + np.sum(S_val * P_hat))


def tdggm_ebic(
    P_hat: np.ndarray,
    B_hat: np.ndarray,
    Delta_hat: np.ndarray,
    S: np.ndarray,
    n: int,
    gamma: float = 0.5,
    tol: float = 1e-3,
) -> float:
    """Extended BIC (Foygel & Drton, 2010) for TDGGM model selection.

    Counts effective free parameters: p diagonal entries + K within-cluster B_{kk}
    + nonzero cross-cluster B_{kl} (k < l) + nonzero upper-triangular Delta_{ij}.
    """
    p = P_hat.shape[0]
    K = B_hat.shape[0]
    nll = gaussian_nll(P_hat, S)
    if not np.isfinite(nll):
        return float("inf")
    iu_p, ju_p = np.triu_indices(p, k=1)
    iu_K, ju_K = np.triu_indices(K, k=1)
    e_delta = int(np.sum(np.abs(Delta_hat[iu_p, ju_p]) > tol))
    e_B = int(np.sum(np.abs(B_hat[iu_K, ju_K]) > tol))
    df = e_delta + e_B
    return float(n * nll + df * np.log(n) + 4.0 * gamma * df * np.log(p))


def support_recovery_metrics(
    Delta_hat: np.ndarray, Delta_true: np.ndarray, tol: float = 1e-3
) -> Dict[str, float]:
    """Compute precision, recall, F1, and PR-AUC for upper-triangular support recovery of Delta."""
    p = Delta_true.shape[0]
    iu, ju = np.triu_indices(p, k=1)
    y_true = (np.abs(Delta_true[iu, ju]) > 1e-8).astype(int)
    scores = np.abs(Delta_hat[iu, ju])
    hat_nz = scores > tol

    tp = int(np.sum((y_true == 1) & hat_nz))
    fp = int(np.sum((y_true == 0) & hat_nz))
    fn = int(np.sum((y_true == 1) & (~hat_nz)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    pr_auc = float(average_precision_score(y_true, scores)) if np.sum(y_true) > 0 else np.nan
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pr_auc": pr_auc,
        "nnz_hat": int(np.sum(hat_nz)),
    }
