"""Experiment 1: Algorithmic verification against CVXPY, convergence, PD trajectory, and scalability."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tdggm.admm import solve_tdggm_admm
from tdggm.baselines import solve_tdggm_cvxpy
from tdggm.dgp import generate_tdggm_precision, sample_gaussian_data
from tdggm.metrics import relative_frobenius_error
from tdggm.operators import check_C_Z_feasibility


def run_exp1():
    out_tables = ROOT / "results" / "tables"
    out_figs = ROOT / "results" / "figures"
    out_tables.mkdir(parents=True, exist_ok=True)
    out_figs.mkdir(parents=True, exist_ok=True)

    lam, lam_B, alpha = 0.08, 0.15, 1e-4

    # --- Part A: Exactness & Verification vs. CVXPY (p = 20, 40, 60) ---
    verif_rows = []
    hist_p40 = {}

    for p, K, n, seed in [(20, 4, 200, 101), (40, 4, 400, 202), (60, 5, 600, 303)]:
        truth = generate_tdggm_precision(p=p, K=K, seed=seed)
        _, S = sample_gaussian_data(truth.Sigma_true, n=n, seed=seed + 1)
        ref = solve_tdggm_cvxpy(S, truth.g, lam, lam_B, alpha=alpha, eps=1e-7)

        for label, adaptive in [("Theory (fixed rho=1.0)", False), ("Adaptive rho", True)]:
            res = solve_tdggm_admm(
                S,
                truth.g,
                lam,
                lam_B,
                alpha=alpha,
                rho=1.0,
                max_iter=3000,
                tol_prim=1e-6,
                tol_dual=1e-6,
                adaptive_rho=adaptive,
                track_history=(p == 40),
            )
            rel_obj = abs(res.objective - ref["objective"]) / max(1.0, abs(ref["objective"]))
            rel_P = relative_frobenius_error(res.P, ref["P"])
            feas = check_C_Z_feasibility(res.Delta, truth.struct)
            eig_P = float(np.linalg.eigvalsh(res.P)[0])
            eig_TD = float(np.linalg.eigvalsh(res.T + res.Delta)[0])

            verif_rows.append(
                {
                    "p": p,
                    "K": K,
                    "Method": label,
                    "Iters": res.n_iter,
                    "ADMM_Time_s": round(res.time_total, 4),
                    "CVXPY_Time_s": round(ref["time_total"], 4),
                    "Speedup": round(ref["time_total"] / res.time_total, 1),
                    "Rel_Obj_Gap": rel_obj,
                    "Rel_P_Diff": rel_P,
                    "Max_CZ_Viol": feas["max_block_sum_error"],
                    "Min_Eig_P": round(eig_P, 4),
                    "Min_Eig_TD": round(eig_TD, 4),
                }
            )
            if p == 40:
                hist_p40[label] = res.history

    df_verif = pd.DataFrame(verif_rows)
    df_verif.to_csv(out_tables / "table1_verification_speedup.csv", index=False)
    print("=== Table 1: Algorithmic Verification & Speedup vs. CVXPY ===")
    print(df_verif.to_string(index=False))

    # --- Part B: Scalability up to p = 200 & Profiling (3 reps) ---
    dims = [(20, 4, True), (40, 4, True), (60, 5, True), (100, 5, False), (150, 5, False), (200, 5, False)]
    scale_rows = []
    for p, K, run_cvx in dims:
        t_tot, t_b1, t_b2, iters_l, t_cvx = [], [], [], [], []
        for rep in range(3):
            truth = generate_tdggm_precision(p=p, K=K, seed=300 + p + rep)
            _, S = sample_gaussian_data(truth.Sigma_true, n=2 * p, seed=400 + p + rep)
            res = solve_tdggm_admm(S, truth.g, lam, lam_B, alpha=alpha, tol_prim=1e-5, tol_dual=1e-5, adaptive_rho=True)
            t_tot.append(res.time_total)
            t_b1.append(res.time_block1)
            t_b2.append(res.time_block2)
            iters_l.append(res.n_iter)
            if run_cvx:
                ref = solve_tdggm_cvxpy(S, truth.g, lam, lam_B, alpha=alpha, eps=1e-6)
                t_cvx.append(ref["time_total"])
        m_tot = float(np.mean(t_tot))
        m_b1 = float(np.mean(t_b1))
        m_b2 = float(np.mean(t_b2))
        m_cvx = float(np.mean(t_cvx)) if run_cvx else np.nan
        scale_rows.append(
            {
                "p": p,
                "K": K,
                "ADMM_Time_s": round(m_tot, 4),
                "ADMM_Iters": round(float(np.mean(iters_l)), 1),
                "Block1_Pct": round(100.0 * m_b1 / m_tot, 1),
                "Block2_Pct": round(100.0 * m_b2 / m_tot, 1),
                "CVXPY_Time_s": round(m_cvx, 4) if run_cvx else np.nan,
                "Speedup": round(m_cvx / m_tot, 1) if run_cvx else np.nan,
            }
        )
    df_scale = pd.DataFrame(scale_rows)
    df_scale.to_csv(out_tables / "supp_scalability.csv", index=False)
    print("\n=== Supplement Table: Scalability & Component Breakdown ===")
    print(df_scale.to_string(index=False))

    # --- Part C: Initial rho0 Robustness (p = 40) ---
    truth40 = generate_tdggm_precision(p=40, K=4, within_val=-0.07, cross_val=0.06, dev_mag=0.55, min_eig=0.8, seed=701)
    _, S40 = sample_gaussian_data(truth40.Sigma_true, n=200, seed=702)
    rho_rows = []
    for rho0 in [0.05, 0.2, 1.0, 5.0, 25.0]:
        r_fix = solve_tdggm_admm(S40, truth40.g, lam=0.10, lam_B=0.15, alpha=alpha, rho=rho0, adaptive_rho=False, max_iter=3000)
        r_adp = solve_tdggm_admm(S40, truth40.g, lam=0.10, lam_B=0.15, alpha=alpha, rho=rho0, adaptive_rho=True, max_iter=3000)
        rho_rows.append(
            {
                "rho0": rho0,
                "Fixed_Iters": r_fix.n_iter,
                "Adaptive_Iters": r_adp.n_iter,
                "Fixed_Time_s": round(r_fix.time_total, 4),
                "Adaptive_Time_s": round(r_adp.time_total, 4),
            }
        )
    df_rho = pd.DataFrame(rho_rows)
    df_rho.to_csv(out_tables / "supp_rho_robustness.csv", index=False)
    print("\n=== Supplement Table: Initial rho0 Robustness ===")
    print(df_rho.to_string(index=False))

    # --- Plot Main Figure 1 (3-panel: Convergence, PD Trajectory, Scalability) ---
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))

    # (a) Convergence curves (p=40)
    h_th = hist_p40["Theory (fixed rho=1.0)"]
    h_ad = hist_p40["Adaptive rho"]
    it_th = np.arange(1, len(h_th["r_prim"]) + 1)
    it_ad = np.arange(1, len(h_ad["r_prim"]) + 1)

    axes[0].semilogy(it_th, h_th["r_prim"], color="#4C72B0", ls="--", lw=1.5, label=r"Fixed $\rho$: $\|\mathbf{r}^{(t)}\|_F$")
    axes[0].semilogy(it_th, h_th["r_dual"], color="#4C72B0", ls=":", lw=1.5, label=r"Fixed $\rho$: $\|\mathbf{s}^{(t)}\|_F$")
    axes[0].semilogy(it_ad, h_ad["r_prim"], color="#C44E52", ls="-", lw=2.2, label=r"Adaptive $\rho$: $\|\mathbf{r}^{(t)}\|_F$")
    axes[0].semilogy(it_ad, h_ad["r_dual"], color="#DD8452", ls="-.", lw=1.9, label=r"Adaptive $\rho$: $\|\mathbf{s}^{(t)}\|_F$")
    axes[0].axhline(1e-6, color="gray", ls="--", lw=0.8, alpha=0.7)
    axes[0].set_title(r"(a) Residual Convergence ($p=40$)")
    axes[0].set_xlabel("Iteration $t$")
    axes[0].set_ylabel("Residual norm (log scale)")
    axes[0].legend(frameon=False, loc="upper right")

    # (b) Positive-definiteness trajectory (Adaptive rho, p=40)
    eig_P = np.array(h_ad["eig_min_P"])
    eig_TD = np.array(h_ad["eig_min_TD"])
    weyl_lb = eig_P - np.array(h_ad["r_prim"])
    axes[1].plot(it_ad, eig_P, color="#1f77b4", lw=2.0, label=r"$\lambda_{\min}(\mathbf{P}^{(t)})$")
    axes[1].plot(it_ad, eig_TD, color="#C44E52", ls="--", lw=1.8, label=r"$\lambda_{\min}(\mathbf{T}^{(t)}+\mathbf{\Delta}^{(t)})$")
    axes[1].plot(it_ad, weyl_lb, color="#55A868", ls=":", lw=1.7, label=r"Weyl LB: $\lambda_{\min}(\mathbf{P}^{(t)}) - \|\mathbf{r}^{(t)}\|_F$")
    axes[1].axhline(0.0, color="black", lw=0.8, alpha=0.6)
    axes[1].set_title("(b) Positive-Definiteness Trajectory")
    axes[1].set_xlabel("Iteration $t$")
    axes[1].set_ylabel("Minimum eigenvalue")
    axes[1].legend(frameon=False, loc="lower right")

    # (c) Wall-clock scalability vs CVXPY
    axes[2].semilogy(df_scale["p"], df_scale["ADMM_Time_s"], marker="o", lw=2.2, color="#1f77b4", label="Grouped Two-Block ADMM")
    df_cvx = df_scale.dropna(subset=["CVXPY_Time_s"])
    axes[2].semilogy(df_cvx["p"], df_cvx["CVXPY_Time_s"], marker="s", lw=2.2, ls="--", color="#C44E52", label="CVXPY (Clarabel)")
    for _, row in df_cvx.iterrows():
        axes[2].annotate(
            f"{row['Speedup']:.0f}x",
            xy=(row["p"], row["CVXPY_Time_s"]),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            color="#C44E52",
            fontweight="bold",
        )
    axes[2].set_title(r"(c) Wall-Clock Runtime vs. Dimension $p$")
    axes[2].set_xlabel("Dimension $p$")
    axes[2].set_ylabel("Runtime (seconds, log scale)")
    axes[2].legend(frameon=False, loc="lower right")

    plt.tight_layout()
    fig.savefig(out_figs / "fig1_algorithmic.pdf", bbox_inches="tight")
    fig.savefig(out_figs / "fig1_algorithmic.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Plot Supplement Figure S1 (Runtime breakdown + rho0 robustness) ---
    fig_s, axes_s = plt.subplots(1, 2, figsize=(10.6, 3.8))
    x_pos = np.arange(len(df_scale))
    b1 = df_scale["Block1_Pct"].values
    b2 = df_scale["Block2_Pct"].values
    oth = np.maximum(0.0, 100.0 - b1 - b2)
    axes_s[0].bar(x_pos, b1, label=r"Block 1: Eigendecomp. $O(p^3)$", color="#4C72B0")
    axes_s[0].bar(x_pos, b2, bottom=b1, label=r"Block 2: Exact LASSO $O(p^2\log p)$", color="#55A868")
    axes_s[0].bar(x_pos, oth, bottom=b1 + b2, label="Dual update & residuals", color="#CCCCCC")
    axes_s[0].set_xticks(x_pos)
    axes_s[0].set_xticklabels([str(v) for v in df_scale["p"]])
    axes_s[0].set_ylim(0, 132)
    axes_s[0].set_xlabel("Dimension $p$")
    axes_s[0].set_ylabel("Share of total runtime (%)")
    axes_s[0].set_title("(a) ADMM Per-Iteration Runtime Breakdown")
    axes_s[0].legend(frameon=False, loc="upper center")

    x_r = np.arange(len(df_rho))
    w = 0.36
    axes_s[1].bar(x_r - w / 2, df_rho["Fixed_Iters"], width=w, color="#4C72B0", label=r"Fixed $\rho$")
    axes_s[1].bar(x_r + w / 2, df_rho["Adaptive_Iters"], width=w, color="#C44E52", label=r"Adaptive $\rho$")
    axes_s[1].set_xticks(x_r)
    axes_s[1].set_xticklabels([str(v) for v in df_rho["rho0"]])
    axes_s[1].set_xlabel(r"Initial penalty $\rho^{(0)}$")
    axes_s[1].set_ylabel("Iterations to convergence")
    axes_s[1].set_title(r"(b) Robustness to Initial $\rho^{(0)}$")
    axes_s[1].legend(frameon=False)

    plt.tight_layout()
    fig_s.savefig(out_figs / "figS1_profiling_rho.pdf", bbox_inches="tight")
    fig_s.savefig(out_figs / "figS1_profiling_rho.png", dpi=300, bbox_inches="tight")
    plt.close(fig_s)


if __name__ == "__main__":
    run_exp1()
