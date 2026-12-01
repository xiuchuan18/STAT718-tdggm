"""Experiment 2: Moderate-dimension statistical comparison against baselines + heatmap + lambda path."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tdggm.admm import solve_tdggm_admm
from tdggm.baselines import (
    solve_glasso_baseline,
    solve_pure_template,
    solve_ridge_inverse,
)
from tdggm.dgp import generate_tdggm_precision, sample_gaussian_data
from tdggm.metrics import (
    gaussian_nll,
    relative_frobenius_error,
    spectral_norm_error,
    steins_loss,
    support_recovery_metrics,
    tdggm_ebic,
)


def tune_tdggm_nll_and_ebic(S_tr, S_va, n_tr, g, struct, alpha=1e-4):
    """Fit TDGGM over a small (lam, lam_B) grid and return both Val-NLL and EBIC winners."""
    best_nll, res_nll = float("inf"), None
    best_ebic, res_ebic = float("inf"), None
    for lam in [0.04, 0.08, 0.14, 0.22]:
        for lam_B in [0.05, 0.20, 0.50]:
            res = solve_tdggm_admm(
                S_tr,
                g,
                lam=lam,
                lam_B=lam_B,
                alpha=alpha,
                tol_prim=1e-5,
                tol_dual=1e-5,
                max_iter=1500,
                adaptive_rho=True,
                struct=struct,
            )
            val_nll = gaussian_nll(res.P, S_va)
            if val_nll < best_nll:
                best_nll, res_nll = val_nll, res
            ebic_val = tdggm_ebic(res.P, res.B, res.Delta, S_tr, n=n_tr, gamma=0.5)
            if ebic_val < best_ebic:
                best_ebic, res_ebic = ebic_val, res
    return res_nll, res_ebic


def tune_pure_template(S_tr, S_va, g, struct, alpha=1e-4):
    best_nll, best_res = float("inf"), None
    for lam_B in [0.02, 0.10, 0.30, 0.80]:
        res = solve_pure_template(
            S_tr, g, lam_B=lam_B, alpha=alpha, tol_prim=1e-5, tol_dual=1e-5, max_iter=1500, struct=struct
        )
        v = gaussian_nll(res.P, S_va)
        if v < best_nll:
            best_nll, best_res = v, res
    return best_res


def tune_glasso(S_tr, S_va, alpha=1e-4):
    best_nll, best_P = float("inf"), None
    for lam_gl in np.geomspace(0.015, 0.25, 8):
        P_hat = solve_glasso_baseline(S_tr, lam_gl=float(lam_gl), alpha=alpha)
        v = gaussian_nll(P_hat, S_va)
        if v < best_nll:
            best_nll, best_P = v, P_hat
    return best_P


def run_exp2():
    out_tables = ROOT / "results" / "tables"
    out_figs = ROOT / "results" / "figures"
    out_tables.mkdir(parents=True, exist_ok=True)
    out_figs.mkdir(parents=True, exist_ok=True)

    p, K = 40, 4
    sample_sizes = [100, 200, 500]
    n_reps = 30
    alpha = 1e-4

    truth = generate_tdggm_precision(
        p=p,
        K=K,
        within_val=-0.07,
        cross_val=0.06,
        cross_density=0.35,
        dev_mag=0.55,
        dev_pairs_per_block=1,
        min_eig=0.8,
        seed=555,
    )

    records = []
    example_mats = {}

    for n in sample_sizes:
        for rep in range(n_reps):
            rng = np.random.default_rng(1000 * n + rep)
            _, S_tr = sample_gaussian_data(truth.Sigma_true, n=n, rng=rng)
            _, S_va = sample_gaussian_data(truth.Sigma_true, n=200, rng=rng)

            # 1. TDGGM (Val-NLL & EBIC)
            res_nll, res_ebic = tune_tdggm_nll_and_ebic(S_tr, S_va, n, truth.g, truth.struct, alpha=alpha)
            sup_nll = support_recovery_metrics(res_nll.Delta, truth.Delta_true, tol=1e-3)
            sup_ebic = support_recovery_metrics(res_ebic.Delta, truth.Delta_true, tol=1e-3)

            records.append(
                {
                    "n": n,
                    "Method": "TDGGM (Ours)",
                    "Rel_Frob": relative_frobenius_error(res_nll.P, truth.P_true),
                    "Spec_Err": spectral_norm_error(res_nll.P, truth.P_true),
                    "Steins_Loss": steins_loss(res_nll.P, truth.Sigma_true),
                    "Delta_PRAUC": sup_nll["pr_auc"],
                    "Delta_F1_EBIC": sup_ebic["f1"],
                }
            )

            # 2. Pure Block Template
            res_pt = tune_pure_template(S_tr, S_va, truth.g, truth.struct, alpha=alpha)
            records.append(
                {
                    "n": n,
                    "Method": "Pure Template (Delta=0)",
                    "Rel_Frob": relative_frobenius_error(res_pt.P, truth.P_true),
                    "Spec_Err": spectral_norm_error(res_pt.P, truth.P_true),
                    "Steins_Loss": steins_loss(res_pt.P, truth.Sigma_true),
                    "Delta_PRAUC": np.nan,
                    "Delta_F1_EBIC": np.nan,
                }
            )

            # 3. Graphical Lasso
            P_gl = tune_glasso(S_tr, S_va, alpha=alpha)
            records.append(
                {
                    "n": n,
                    "Method": "Graphical Lasso",
                    "Rel_Frob": relative_frobenius_error(P_gl, truth.P_true),
                    "Spec_Err": spectral_norm_error(P_gl, truth.P_true),
                    "Steins_Loss": steins_loss(P_gl, truth.Sigma_true),
                    "Delta_PRAUC": np.nan,
                    "Delta_F1_EBIC": np.nan,
                }
            )

            # 4. Ridge Sample Inverse
            P_ri = solve_ridge_inverse(S_tr, alpha=alpha)
            records.append(
                {
                    "n": n,
                    "Method": "Ridge Sample Inverse",
                    "Rel_Frob": relative_frobenius_error(P_ri, truth.P_true),
                    "Spec_Err": spectral_norm_error(P_ri, truth.P_true),
                    "Steins_Loss": steins_loss(P_ri, truth.Sigma_true),
                    "Delta_PRAUC": np.nan,
                    "Delta_F1_EBIC": np.nan,
                }
            )

            if n == 500 and rep == 0:
                example_mats = {
                    "P_true": truth.P_true,
                    "P_td": res_nll.P,
                    "Delta_td": res_ebic.Delta,
                    "P_gl": P_gl,
                }

    summary = (
        pd.DataFrame(records)
        .groupby(["n", "Method"], sort=False)
        .agg(
            Rel_Frob_mean=("Rel_Frob", "mean"),
            Rel_Frob_std=("Rel_Frob", "std"),
            Spec_Err_mean=("Spec_Err", "mean"),
            Spec_Err_std=("Spec_Err", "std"),
            Steins_mean=("Steins_Loss", "mean"),
            Steins_std=("Steins_Loss", "std"),
            PRAUC_mean=("Delta_PRAUC", "mean"),
            PRAUC_std=("Delta_PRAUC", "std"),
            F1_EBIC_mean=("Delta_F1_EBIC", "mean"),
            F1_EBIC_std=("Delta_F1_EBIC", "std"),
        )
        .reset_index()
    )
    summary.to_csv(out_tables / "table2_statistical.csv", index=False)
    print("\n=== Table 2: Statistical Comparison (p=40, K=4, 30 reps) ===")
    print(summary.round(4).to_string(index=False))

    # --- Plot Main Figure 2: 4-Panel Off-Diagonal Heatmap (n=500, rep=0) ---
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5})
    fig, axes = plt.subplots(1, 4, figsize=(13.6, 3.4))

    def offdiag(M):
        A = M.copy()
        np.fill_diagonal(A, 0.0)
        return A

    vmax = 0.55
    panels = [
        (offdiag(example_mats["P_true"]), r"(a) True $\mathbf{P}^*_{\mathrm{off}}$"),
        (offdiag(example_mats["P_td"]), r"(b) TDGGM $\hat{\mathbf{P}}_{\mathrm{off}}$"),
        (offdiag(example_mats["P_gl"]), r"(c) GLasso $\hat{\mathbf{P}}_{\mathrm{GL,off}}$"),
        (example_mats["Delta_td"], r"(d) Recovered $\hat{\mathbf{\Delta}}$ (EBIC)"),
    ]
    im = None
    for ax, (mat, title) in zip(axes, panels):
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="equal")
        ax.set_title(title)
        ax.set_xticks([0, 10, 20, 30, 39])
        ax.set_yticks([0, 10, 20, 30, 39])
        for b in [9.5, 19.5, 29.5]:
            ax.axhline(b, color="black", lw=0.6, alpha=0.45)
            ax.axvline(b, color="black", lw=0.6, alpha=0.45)

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, pad=0.02)
    cbar.set_label("Off-diagonal precision value")
    fig.savefig(out_figs / "fig2_heatmaps.pdf", bbox_inches="tight")
    fig.savefig(out_figs / "fig2_heatmaps.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Supplement: Lambda Regularization Path (n=200) ---
    rng_p = np.random.default_rng(702)
    _, S_tr_p = sample_gaussian_data(truth.Sigma_true, n=200, rng=rng_p)
    _, S_va_p = sample_gaussian_data(truth.Sigma_true, n=200, rng=rng_p)
    lam_rows = []
    for lam in [0.02, 0.05, 0.08, 0.12, 0.16, 0.22, 0.30, 0.45]:
        res = solve_tdggm_admm(S_tr_p, truth.g, lam=lam, lam_B=0.15, alpha=alpha, struct=truth.struct)
        sup = support_recovery_metrics(res.Delta, truth.Delta_true, tol=1e-3)
        lam_rows.append(
            {
                "lambda": lam,
                "Val_NLL": gaussian_nll(res.P, S_va_p),
                "EBIC": tdggm_ebic(res.P, res.B, res.Delta, S_tr_p, n=200, gamma=0.5),
                "Delta_nnz": sup["nnz_hat"],
                "Delta_F1": sup["f1"],
                "Delta_PRAUC": sup["pr_auc"],
            }
        )
    df_lam = pd.DataFrame(lam_rows)
    df_lam.to_csv(out_tables / "supp_lambda_path.csv", index=False)

    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False})
    fig_l, ax1 = plt.subplots(figsize=(5.6, 3.6))
    l1 = ax1.plot(df_lam["lambda"], df_lam["Val_NLL"], marker="o", color="#1f77b4", lw=2.0, label="Validation NLL")
    ax1.set_xlabel(r"Deviation penalty $\lambda$ ($\lambda_{\mathbf{B}}=0.15$)")
    ax1.set_ylabel("Validation NLL", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    l2 = ax2.plot(df_lam["lambda"], df_lam["Delta_F1"], marker="s", ls="--", color="#C44E52", lw=1.8, label=r"$\hat{\mathbf{\Delta}}$ Support F1")
    ax2.set_ylabel(r"$\hat{\mathbf{\Delta}}$ Support F1", color="#C44E52")
    ax2.tick_params(axis="y", labelcolor="#C44E52")
    ax2.set_ylim(-0.05, 1.05)
    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], frameon=False, loc="center right")
    ax1.set_title(r"Estimation vs. Support-Recovery Trade-Off in $\lambda$")
    plt.tight_layout()
    fig_l.savefig(out_figs / "figS2_lambda_path.pdf", bbox_inches="tight")
    fig_l.savefig(out_figs / "figS2_lambda_path.png", dpi=300, bbox_inches="tight")
    plt.close(fig_l)


if __name__ == "__main__":
    run_exp2()
