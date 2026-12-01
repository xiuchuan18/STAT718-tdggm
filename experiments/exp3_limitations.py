"""Experiment 3 (Brief): Honest limitations stress test (complete Z misspecification & n < p)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tdggm.admm import solve_tdggm_admm
from tdggm.baselines import solve_glasso_baseline, solve_pure_template
from tdggm.dgp import generate_tdggm_precision, sample_gaussian_data
from tdggm.metrics import gaussian_nll, relative_frobenius_error, steins_loss
from tdggm.operators import build_block_structure


def run_exp3():
    out_tables = ROOT / "results" / "tables"
    out_tables.mkdir(parents=True, exist_ok=True)

    alpha = 1e-4
    n_reps = 30
    records = []

    truth40 = generate_tdggm_precision(
        p=40, K=4, within_val=-0.07, cross_val=0.06, dev_mag=0.55, min_eig=0.8, seed=701
    )
    truth60 = generate_tdggm_precision(
        p=60, K=5, within_val=-0.06, cross_val=0.05, dev_mag=0.50, min_eig=0.8, seed=901
    )

    scenarios = [
        ("Correct Z (p=40, n=200)", truth40, 200, False),
        ("Random Z (p=40, n=200)", truth40, 200, True),
        ("High-dim (p=60, n=40)", truth60, 40, False),
    ]

    for scen_idx, (scen_name, truth, n_tr, randomize_z) in enumerate(scenarios):
        for rep in range(n_reps):
            rng = np.random.default_rng(8500 + scen_idx * 100 + rep)
            _, S_t = sample_gaussian_data(truth.Sigma_true, n=n_tr, rng=rng)
            _, S_v = sample_gaussian_data(truth.Sigma_true, n=150, rng=rng)

            g_obs = rng.permutation(truth.g) if randomize_z else truth.g
            struct_obs = build_block_structure(g_obs)

            # Tune TDGGM
            best_td, best_nll = None, float("inf")
            lam_grid = [0.08, 0.16, 0.28] if n_tr < truth.struct.p else [0.05, 0.10, 0.18]
            for lam in lam_grid:
                for lam_B in [0.05, 0.25]:
                    r = solve_tdggm_admm(S_t, g_obs, lam=lam, lam_B=lam_B, alpha=alpha, struct=struct_obs)
                    v = gaussian_nll(r.P, S_v)
                    if v < best_nll:
                        best_nll, best_td = v, r

            # Tune Pure Template
            best_pt, best_nll = None, float("inf")
            for lam_B in [0.05, 0.20, 0.60]:
                r = solve_pure_template(S_t, g_obs, lam_B=lam_B, alpha=alpha, struct=struct_obs)
                v = gaussian_nll(r.P, S_v)
                if v < best_nll:
                    best_nll, best_pt = v, r

            # Tune GLasso
            best_gl, best_nll = None, float("inf")
            gl_grid = np.geomspace(0.05, 0.45, 6) if n_tr < truth.struct.p else np.geomspace(0.02, 0.25, 6)
            for lgl in gl_grid:
                P_g = solve_glasso_baseline(S_t, lam_gl=float(lgl), alpha=alpha)
                v = gaussian_nll(P_g, S_v)
                if v < best_nll:
                    best_nll, best_gl = v, P_g

            for m_name, P_hat in [("TDGGM", best_td.P), ("Pure Template", best_pt.P), ("GLasso", best_gl)]:
                records.append(
                    {
                        "Scenario": scen_name,
                        "Method": m_name,
                        "Rel_Frob": relative_frobenius_error(P_hat, truth.P_true),
                        "Steins_Loss": steins_loss(P_hat, truth.Sigma_true),
                    }
                )

    df = (
        pd.DataFrame(records)
        .groupby(["Scenario", "Method"], sort=False)
        .agg(
            Rel_Frob_mean=("Rel_Frob", "mean"),
            Rel_Frob_std=("Rel_Frob", "std"),
            Steins_mean=("Steins_Loss", "mean"),
            Steins_std=("Steins_Loss", "std"),
        )
        .reset_index()
    )
    df.to_csv(out_tables / "table3_limitations.csv", index=False)
    print("\n=== Table 3: Limitations Stress Test (30 reps) ===")
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    run_exp3()
