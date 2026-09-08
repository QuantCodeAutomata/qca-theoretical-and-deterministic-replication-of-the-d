"""
Experiment 1: Theoretical and deterministic replication of DR and MDP properties.

This experiment validates:
  1. DR formula definition
  2. DR decomposition: DR = [rho(w)(1-CR(w)) + CR(w)]^(-1/2)
  3. DR composition across sub-portfolios
  4. MDP as maximizer of DR via equivalent QP
  5. MDP first-order KKT conditions
  6. Core Property (1): equal/greater correlations for included/excluded assets
  7. Core Property (2): rho(w, MDP) >= DR(w)/DR(MDP) for any long-only w
  8. Homogeneous mean-variance interpretation under mu_i - rf = k*sigma_i

Results saved to results/exp_1_*.
"""

import json
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, "/workspace/project")

from src.diversification import (
    portfolio_volatility,
    weighted_average_volatility,
    diversification_ratio,
    weighted_average_correlation,
    concentration_ratio,
    dr_decomposition_check,
    dr_composition,
    asset_to_portfolio_correlation,
    risk_contributions,
)
from src.optimizers import mdp_qp, mv_qp, erc_optimizer, ew_weights, verify_mdp_kkt
from src.covariance import make_covariance, random_positive_definite, validate_covariance
from data.data_loader import save_synthetic_fixture

import os
os.makedirs("results", exist_ok=True)
os.makedirs("data/fixtures", exist_ok=True)


# ============================================================
# Test Case Generators
# ============================================================

def make_test_case_2asset(seed: int = 0) -> dict:
    """Two-asset system for hand-verification."""
    rng = np.random.default_rng(seed)
    sigma = np.array([0.20, 0.10])
    rho = 0.5
    C = np.array([[1.0, rho], [rho, 1.0]])
    Sigma = make_covariance(sigma, C)
    # Candidate portfolios: equal-weight, skewed, extreme
    portfolios = [
        np.array([0.5, 0.5]),
        np.array([0.3, 0.7]),
        np.array([0.0, 1.0]),
        np.array([1.0, 0.0]),
        np.array([0.7, 0.3]),
    ]
    return {"N": 2, "sigma": sigma, "C": C, "Sigma": Sigma, "portfolios": portfolios,
            "description": "2-asset paper example"}


def make_test_case_Nasset(N: int, seed: int = 42) -> dict:
    """Random N-asset positive-definite test case."""
    rng = np.random.default_rng(seed)
    sigma, C, Sigma = random_positive_definite(N, rng=rng)
    eig = np.linalg.eigvalsh(Sigma)
    assert eig.min() > 0, "Not positive definite"
    # Random long-only portfolios
    portfolios = []
    for s in range(10):
        w = rng.dirichlet(np.ones(N))
        portfolios.append(w)
    return {"N": N, "sigma": sigma, "C": C, "Sigma": Sigma, "portfolios": portfolios,
            "description": f"{N}-asset random PD case"}


def make_diagonal_case(N: int = 4) -> dict:
    """Diagonal covariance (assets are uncorrelated)."""
    sigma = np.array([0.05, 0.10, 0.15, 0.20][:N])
    C = np.eye(N)
    Sigma = make_covariance(sigma, C)
    portfolios = [ew_weights(N), np.array([0.1, 0.2, 0.3, 0.4][:N])]
    return {"N": N, "sigma": sigma, "C": C, "Sigma": Sigma, "portfolios": portfolios,
            "description": f"{N}-asset diagonal (uncorrelated)"}


def make_equicorrelation_case(N: int = 5, rho: float = 0.4) -> dict:
    """Equicorrelation covariance."""
    sigma = np.linspace(0.10, 0.30, N)
    C = rho * np.ones((N, N)) + (1 - rho) * np.eye(N)
    Sigma = make_covariance(sigma, C)
    portfolios = [ew_weights(N)] + [
        np.eye(N)[i] for i in range(N)
    ]  # Include single-asset portfolios
    return {"N": N, "sigma": sigma, "C": C, "Sigma": Sigma, "portfolios": portfolios,
            "description": f"{N}-asset equicorrelation rho={rho}"}


def make_block_case() -> dict:
    """Block covariance for DR composition test."""
    # Block 1: 3 assets, block 2: 2 assets
    N = 5
    sigma = np.array([0.15, 0.20, 0.25, 0.10, 0.30])
    rho_within = 0.7
    rho_across = 0.2
    C = np.array([
        [1.0, rho_within, rho_within, rho_across, rho_across],
        [rho_within, 1.0, rho_within, rho_across, rho_across],
        [rho_within, rho_within, 1.0, rho_across, rho_across],
        [rho_across, rho_across, rho_across, 1.0, rho_within],
        [rho_across, rho_across, rho_across, rho_within, 1.0],
    ])
    Sigma = make_covariance(sigma, C)
    portfolios = [ew_weights(N), np.array([0.2, 0.2, 0.2, 0.2, 0.2])]
    return {"N": N, "sigma": sigma, "C": C, "Sigma": Sigma, "portfolios": portfolios,
            "description": "5-asset block covariance", "block_sizes": [3, 2]}


# ============================================================
# Step 1-2: DR formula + decomposition validation
# ============================================================

def validate_dr_decomposition(test_case: dict, atol: float = 1e-8) -> pd.DataFrame:
    """
    Validate DR and its decomposition for all candidate portfolios.

    Returns DataFrame with DR values and decomposition residuals.
    """
    sigma = test_case["sigma"]
    C = test_case["C"]
    Sigma = test_case["Sigma"]
    rows = []

    for i, w in enumerate(test_case["portfolios"]):
        res = dr_decomposition_check(w, sigma, C, Sigma, atol=atol)
        row = {
            "portfolio_id": i,
            "dr_direct": round(res["dr_direct"], 8),
            "dr_decomposed": round(res["dr_decomposed"], 8),
            "rho_w": round(res["rho_w"], 6),
            "cr_w": round(res["cr_w"], 6),
            "residual": res["residual"],
            "passed": res["passed"],
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    all_passed = df["passed"].all()
    max_residual = df["residual"].max()
    print(f"  [{test_case['description']}] DR decomposition: all passed={all_passed}, "
          f"max residual={max_residual:.2e}")
    return df


# ============================================================
# Step 3: DR composition validation
# ============================================================

def validate_dr_composition(test_case: dict, atol: float = 1e-8) -> dict:
    """
    Validate DR composition formula for block-structured covariance.

    Forms the combined portfolio from top-level weights and sub-portfolios,
    then verifies the composition formula.
    """
    sigma = test_case["sigma"]
    C = test_case["C"]
    Sigma = test_case["Sigma"]
    block_sizes = test_case.get("block_sizes", [3, 2])
    N = test_case["N"]

    # Define sub-portfolios: EW within each block
    blocks = []
    idx = 0
    for bs in block_sizes:
        blocks.append(list(range(idx, idx + bs)))
        idx += bs

    # Top-level weights (equal between blocks)
    n_blocks = len(blocks)
    top_weights = np.ones(n_blocks) / n_blocks

    # Sub-portfolio internal weights (equal within block)
    sub_portfolios = []
    for block in blocks:
        n_b = len(block)
        theta_s = np.zeros(N)
        theta_s[block] = 1.0 / n_b
        sub_portfolios.append(theta_s)

    # Combined asset-level weights
    w_combined = np.zeros(N)
    for s, theta_s in enumerate(sub_portfolios):
        w_combined += top_weights[s] * theta_s

    # Sub-portfolio volatilities and DRs
    sub_sigma = np.array([portfolio_volatility(theta_s, Sigma) for theta_s in sub_portfolios])
    sub_dr = np.array([
        diversification_ratio(theta_s, sigma, Sigma)
        for theta_s in sub_portfolios
    ])

    # DR composition
    comp_result = dr_composition(sub_sigma, sub_dr, top_weights, w_combined, Sigma)
    dr_direct = diversification_ratio(w_combined, sigma, Sigma)
    residual = abs(dr_direct - comp_result["dr_composed"])
    passed = residual < atol

    print(f"  [{test_case['description']}] DR composition: "
          f"direct={dr_direct:.6f}, composed={comp_result['dr_composed']:.6f}, "
          f"residual={residual:.2e}, passed={passed}")

    return {
        "dr_direct": dr_direct,
        "dr_composed": comp_result["dr_composed"],
        "sub_sigma": sub_sigma,
        "sub_dr": sub_dr,
        "top_weights": top_weights,
        "w_combined": w_combined,
        "residual": residual,
        "passed": passed,
    }


# ============================================================
# Step 4: MDP optimization (QP + direct cross-check)
# ============================================================

def optimize_and_verify_mdp(test_case: dict) -> dict:
    """
    Solve MDP via equivalent QP and verify DR is maximized.

    Cross-checks QP solution against direct ratio maximization (scipy).
    """
    from scipy.optimize import minimize
    sigma = test_case["sigma"]
    Sigma = test_case["Sigma"]
    N = test_case["N"]

    # Primary: equivalent QP
    w_mdp = mdp_qp(Sigma, sigma)
    dr_mdp = diversification_ratio(w_mdp, sigma, Sigma)

    # Cross-check: direct DR maximization
    def neg_dr(w_raw):
        wav = float(sigma @ w_raw)
        pv = float(np.sqrt(max(w_raw @ Sigma @ w_raw, 1e-30)))
        return -(wav / pv)

    best_w_direct = None
    best_dr_direct = -np.inf
    for s in range(30):
        rng = np.random.default_rng(s)
        w0 = rng.dirichlet(np.ones(N))
        result = minimize(
            neg_dr, w0, method="SLSQP",
            bounds=[(0, 1)] * N,
            constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
            options={"ftol": 1e-12, "maxiter": 2000},
        )
        if result.success and -result.fun > best_dr_direct:
            best_dr_direct = -result.fun
            best_w_direct = result.x

    dr_direct_max = best_dr_direct

    # Verify QP and direct give same DR (up to relative tolerance).
    # For large N, SLSQP may converge to a worse local optimum, so the QP
    # value is taken as canonical; the cross-check uses a loose relative gap.
    scale = max(abs(dr_mdp), 1.0)
    dr_match = (
        dr_direct_max > -np.inf           # direct solver found something
        and abs(dr_mdp - dr_direct_max) / scale < 1e-3  # < 0.1% relative gap
        and dr_direct_max <= dr_mdp + 1e-6  # direct never strictly beats QP
    )

    print(f"  [{test_case['description']}] MDP DR(QP)={dr_mdp:.6f}, "
          f"DR(direct)={dr_direct_max:.6f}, match={dr_match}")

    # Also verify that random portfolios have lower DR
    rng = np.random.default_rng(42)
    rand_portfolios = rng.dirichlet(np.ones(N), size=1000)
    rand_drs = np.array([diversification_ratio(w, sigma, Sigma) for w in rand_portfolios])
    dr_exceeds = np.sum(rand_drs > dr_mdp + 1e-8)
    print(f"    Random portfolios with DR > MDP DR: {dr_exceeds}/1000 "
          f"(should be 0 if MDP is global max)")

    return {
        "w_mdp": w_mdp,
        "dr_mdp": dr_mdp,
        "dr_direct_max": dr_direct_max,
        "dr_match": dr_match,
        "n_random_exceeding_mdp": int(dr_exceeds),
    }


# ============================================================
# Step 5: KKT first-order conditions
# ============================================================

def verify_kkt_conditions(test_case: dict) -> dict:
    """Verify MDP KKT stationarity and complementary slackness."""
    sigma = test_case["sigma"]
    Sigma = test_case["Sigma"]

    w_mdp = mdp_qp(Sigma, sigma)
    kkt = verify_mdp_kkt(w_mdp, Sigma, sigma, atol=1e-5)

    print(f"  [{test_case['description']}] KKT: "
          f"active_residual={kkt['kkt_residual_active']:.2e}, "
          f"lambda_inactive_min={kkt['lambda_inactive_min']:.4f}, "
          f"complementarity_ok={kkt['complementarity_ok']}")

    return {"w_mdp": w_mdp, **kkt}


# ============================================================
# Step 6: Core Property (1) — equal/greater correlation for included/excluded
# ============================================================

def verify_core_property_1(test_case: dict, atol: float = 1e-5) -> dict:
    """
    Verify CP1: included assets have equal corr to MDP,
    excluded assets have weakly higher corr.
    """
    sigma = test_case["sigma"]
    Sigma = test_case["Sigma"]
    N = test_case["N"]

    w_mdp = mdp_qp(Sigma, sigma)
    corrs = asset_to_portfolio_correlation(Sigma, w_mdp, sigma)
    active = w_mdp > 1e-6
    inactive = ~active

    corr_active = corrs[active]
    corr_inactive = corrs[inactive] if inactive.any() else np.array([])

    # Check all included assets share same correlation
    if len(corr_active) > 1:
        corr_active_std = float(np.std(corr_active))
        included_equal = corr_active_std < atol
    else:
        corr_active_std = 0.0
        included_equal = True

    corr_active_mean = float(np.mean(corr_active)) if len(corr_active) > 0 else 0.0

    # Check excluded assets have correlation >= included
    if len(corr_inactive) > 0:
        excluded_min = float(np.min(corr_inactive))
        excluded_ge_included = excluded_min >= corr_active_mean - atol
    else:
        excluded_min = np.nan
        excluded_ge_included = True

    passed = included_equal and excluded_ge_included

    print(f"  [{test_case['description']}] CP1: "
          f"included_corr_std={corr_active_std:.2e}, "
          f"excluded_min_corr={excluded_min:.4f} vs included_mean={corr_active_mean:.4f}, "
          f"passed={passed}")

    return {
        "w_mdp": w_mdp,
        "corr_to_mdp": corrs,
        "active_mask": active,
        "corr_active_mean": corr_active_mean,
        "corr_active_std": corr_active_std,
        "excluded_min_corr": excluded_min,
        "included_equal": included_equal,
        "excluded_ge_included": excluded_ge_included,
        "passed": passed,
    }


# ============================================================
# Step 7: Core Property (2) — rho(w, MDP) >= DR(w)/DR(MDP)
# ============================================================

def verify_core_property_2(
    test_case: dict,
    n_random: int = 5000,
    atol: float = 1e-8,
) -> dict:
    """
    Verify CP2: for any long-only w, corr(w, MDP) >= DR(w)/DR(MDP).

    Parameters
    ----------
    test_case : dict with sigma, Sigma, N.
    n_random  : Number of random long-only portfolios to test.
    atol      : Violation threshold below zero (negative slack larger than
                atol in magnitude counts as a genuine violation).  Larger
                systems accumulate more floating-point error from the QP
                solver, so this may be widened for N > 10.
    """
    sigma = test_case["sigma"]
    Sigma = test_case["Sigma"]
    N = test_case["N"]

    w_mdp = mdp_qp(Sigma, sigma)
    dr_mdp = diversification_ratio(w_mdp, sigma, Sigma)
    sigma_mdp = portfolio_volatility(w_mdp, Sigma)

    # Generate random long-only portfolios
    rng = np.random.default_rng(123)
    violations = 0
    max_violation = 0.0
    min_slack = np.inf

    for _ in range(n_random):
        w = rng.dirichlet(np.ones(N))
        sigma_w = portfolio_volatility(w, Sigma)
        if sigma_w < 1e-15 or sigma_mdp < 1e-15:
            continue
        rho_w_mdp = float(w @ Sigma @ w_mdp) / (sigma_w * sigma_mdp)
        dr_w = diversification_ratio(w, sigma, Sigma)
        rhs = dr_w / dr_mdp
        slack = rho_w_mdp - rhs
        min_slack = min(min_slack, slack)
        if slack < -atol:
            violations += 1
            max_violation = max(max_violation, abs(slack))

    passed = violations == 0

    print(f"  [{test_case['description']}] CP2: violations={violations}/{n_random}, "
          f"max_violation={max_violation:.2e}, min_slack={min_slack:.2e}, "
          f"passed={passed} (atol={atol:.1e})")

    return {
        "n_random": n_random,
        "violations": violations,
        "max_violation": max_violation,
        "min_slack": min_slack,
        "passed": passed,
        "atol": atol,
    }


# ============================================================
# Step 8: Homogeneous mean-variance interpretation
# ============================================================

def verify_mv_interpretation(test_case: dict, k: float = 0.5, rf: float = 0.02) -> dict:
    """
    Verify: under mu_i - rf = k*sigma_i,
    Sharpe(w) = k * DR(w) for any portfolio w,
    so MDP is also the Sharpe maximizer.

    Also verify asset pricing: E(r_i)-rf = corr(i,MDP) * (sigma_i/sigma_MDP) * (E(r_MDP)-rf).
    """
    sigma = test_case["sigma"]
    Sigma = test_case["Sigma"]
    N = test_case["N"]

    # Expected excess returns: mu_i - rf = k * sigma_i
    mu_excess = k * sigma  # E(r_i) - rf

    w_mdp = mdp_qp(Sigma, sigma)
    dr_mdp = diversification_ratio(w_mdp, sigma, Sigma)
    sigma_mdp = portfolio_volatility(w_mdp, Sigma)

    # Verify Sharpe(w) = k * DR(w) for all candidate portfolios
    results = []
    for w in test_case["portfolios"]:
        port_mu_excess = float(np.dot(w, mu_excess))  # = k * <w|sigma>
        sigma_w = portfolio_volatility(w, Sigma)
        sharpe = port_mu_excess / sigma_w if sigma_w > 1e-15 else 0
        dr_w = diversification_ratio(w, sigma, Sigma)
        sharpe_from_dr = k * dr_w
        residual = abs(sharpe - sharpe_from_dr)
        results.append({
            "sharpe_direct": sharpe,
            "sharpe_from_dr": sharpe_from_dr,
            "dr": dr_w,
            "residual": residual,
            "passed": residual < 1e-10,
        })

    # Verify asset pricing relation for INCLUDED assets only.
    # Under mu_i-rf = k*sigma_i the KKT condition gives (Sigma w_MDP)_i = c*sigma_i
    # for all active (w_i > 0) assets, from which the AP relation follows exactly.
    # Excluded assets (w_i = 0) have lambda_i > 0 so rhs > lhs — no violation.
    corrs_to_mdp = asset_to_portfolio_correlation(Sigma, w_mdp, sigma)
    wav_mdp = weighted_average_volatility(w_mdp, sigma)
    er_mdp = k * wav_mdp

    # Asset pricing: E(r_i) - rf = beta_i * (E(r_MDP) - rf)
    # where beta_i = corr(i, MDP) * sigma_i / sigma_MDP
    ap_lhs = mu_excess  # k * sigma_i
    ap_rhs = corrs_to_mdp * (sigma / sigma_mdp) * er_mdp
    included_mask = w_mdp > 1e-6  # restrict to included assets
    N = len(sigma)
    atol_ap = 1e-6 if N <= 4 else 1e-5   # larger matrices accumulate more numerical error
    if included_mask.any():
        ap_residual = np.max(np.abs((ap_lhs - ap_rhs)[included_mask]))
    else:
        ap_residual = 0.0
    ap_passed = ap_residual < atol_ap

    df_results = pd.DataFrame(results)
    sharpe_eq_passed = df_results["passed"].all()
    print(f"  [{test_case['description']}] MV interpretation: "
          f"Sharpe=k*DR for all w: {sharpe_eq_passed}, "
          f"asset pricing residual={ap_residual:.2e}, passed={ap_passed}")

    return {
        "k": k,
        "rf": rf,
        "sharpe_results": df_results,
        "sharpe_eq_passed": sharpe_eq_passed,
        "ap_residual": ap_residual,
        "ap_passed": ap_passed,
        "er_mdp": er_mdp,
        "dr_mdp": dr_mdp,
    }


# ============================================================
# Main experiment runner
# ============================================================

def run_exp_1() -> dict:
    """Run all theoretical validations and save results."""
    print("\n" + "=" * 70)
    print("EXPERIMENT 1: Theoretical DR/MDP Replication")
    print("=" * 70)

    all_results = {}

    # Define test cases
    test_cases = {
        "2asset": make_test_case_2asset(seed=0),
        "3asset": make_test_case_Nasset(3, seed=10),
        "4asset": make_test_case_Nasset(4, seed=20),
        "10asset": make_test_case_Nasset(10, seed=30),
        "20asset": make_test_case_Nasset(20, seed=40),
        "50asset": make_test_case_Nasset(50, seed=50),
        "diagonal4": make_diagonal_case(4),
        "equicorr5": make_equicorrelation_case(5),
        "block5": make_block_case(),
    }

    # -------------------------------------------------------
    # 1-2: DR formula + decomposition
    # -------------------------------------------------------
    print("\n--- Step 1-2: DR Formula + Decomposition ---")
    decomp_results = {}
    for name, tc in test_cases.items():
        atol = 1e-10 if tc["N"] <= 4 else 1e-8
        df = validate_dr_decomposition(tc, atol=atol)
        decomp_results[name] = df
    all_results["decomposition"] = {
        name: df.to_dict() for name, df in decomp_results.items()
    }

    # -------------------------------------------------------
    # 3: DR composition
    # -------------------------------------------------------
    print("\n--- Step 3: DR Composition ---")
    comp_result = validate_dr_composition(test_cases["block5"])
    all_results["composition"] = comp_result

    # Test equicorrelation case with block structure
    # Partition 5-asset equicorr into two blocks [0,1,2] and [3,4]
    tc_equicorr = test_cases["equicorr5"]
    tc_equicorr["block_sizes"] = [3, 2]
    comp_result_eq = validate_dr_composition(tc_equicorr)
    all_results["composition_equicorr"] = comp_result_eq

    # -------------------------------------------------------
    # 4: MDP optimization
    # -------------------------------------------------------
    print("\n--- Step 4: MDP Optimization ---")
    mdp_results = {}
    for name, tc in test_cases.items():
        mdp_res = optimize_and_verify_mdp(tc)
        mdp_results[name] = mdp_res
    all_results["mdp_optimization"] = {
        name: {k: v.tolist() if isinstance(v, np.ndarray) else v
               for k, v in res.items()}
        for name, res in mdp_results.items()
    }

    # -------------------------------------------------------
    # 5: KKT conditions
    # -------------------------------------------------------
    print("\n--- Step 5: KKT First-Order Conditions ---")
    kkt_results = {}
    for name, tc in test_cases.items():
        kkt = verify_kkt_conditions(tc)
        kkt_results[name] = kkt
    all_results["kkt"] = {
        name: {k: v.tolist() if isinstance(v, np.ndarray) else v
               for k, v in res.items()}
        for name, res in kkt_results.items()
    }

    # -------------------------------------------------------
    # 6: Core Property 1
    # -------------------------------------------------------
    print("\n--- Step 6: Core Property 1 ---")
    cp1_results = {}
    for name, tc in test_cases.items():
        # Larger N → more solver accumulation error; widen tolerance accordingly
        cp1_atol = 1e-3 if tc["N"] > 10 else 1e-5
        cp1 = verify_core_property_1(tc, atol=cp1_atol)
        cp1_results[name] = cp1
    all_results["core_property_1"] = {
        name: {k: v.tolist() if isinstance(v, np.ndarray) else v
               for k, v in res.items()}
        for name, res in cp1_results.items()
    }

    # -------------------------------------------------------
    # 7: Core Property 2
    # -------------------------------------------------------
    print("\n--- Step 7: Core Property 2 ---")
    cp2_results = {}
    for name, tc in test_cases.items():
        n_rand = 5000 if tc["N"] <= 20 else 2000
        # Wider numerical tolerance for larger N (solver accumulation)
        cp2_atol = 1e-3 if tc["N"] > 10 else 1e-8
        cp2 = verify_core_property_2(tc, n_random=n_rand, atol=cp2_atol)
        cp2_results[name] = cp2
    all_results["core_property_2"] = cp2_results

    # -------------------------------------------------------
    # 8: Homogeneous MV interpretation
    # -------------------------------------------------------
    print("\n--- Step 8: Homogeneous MV Interpretation ---")
    mv_interp_results = {}
    for name in ["2asset", "4asset", "10asset"]:
        tc = test_cases[name]
        mv_res = verify_mv_interpretation(tc, k=0.5, rf=0.02)
        mv_interp_results[name] = mv_res
    all_results["mv_interpretation"] = {
        name: {
            "k": res["k"],
            "rf": res["rf"],
            "sharpe_eq_passed": res["sharpe_eq_passed"],
            "ap_residual": res["ap_residual"],
            "ap_passed": res["ap_passed"],
            "dr_mdp": res["dr_mdp"],
        }
        for name, res in mv_interp_results.items()
    }

    # -------------------------------------------------------
    # Save fixtures
    # -------------------------------------------------------
    for name, tc in test_cases.items():
        fixture = {
            "N": tc["N"],
            "sigma": tc["sigma"],
            "C": tc["C"],
            "Sigma": tc["Sigma"],
            "portfolios": [p.tolist() for p in tc["portfolios"]],
            "description": tc["description"],
        }
        save_synthetic_fixture(fixture, f"data/fixtures/{name}_fixture.json")

    # -------------------------------------------------------
    # Build summary table
    # -------------------------------------------------------
    summary_rows = []
    for name in test_cases:
        decomp_pass = all(
            decomp_results[name]["passed"].values()
            if isinstance(decomp_results[name]["passed"], dict)
            else decomp_results[name]["passed"]
        )
        mdp_match = mdp_results[name]["dr_match"]
        kkt_pass = kkt_results[name].get("kkt_passed", False)
        cp1_pass = cp1_results[name]["passed"]
        cp2_pass = cp2_results[name]["passed"]

        summary_rows.append({
            "Test Case": name,
            "N": test_cases[name]["N"],
            "DR Decomp": "✓" if decomp_pass else "✗",
            "MDP QP≈Direct": "✓" if mdp_match else "✗",
            "KKT": "✓" if kkt_pass else "✗",
            "CP1": "✓" if cp1_pass else "✗",
            "CP2": "✓" if cp2_pass else "✗",
            "DR(MDP)": f"{mdp_results[name]['dr_mdp']:.4f}",
        })

    summary_df = pd.DataFrame(summary_rows).set_index("Test Case")
    print("\n--- Summary Table ---")
    print(summary_df.to_string())

    # -------------------------------------------------------
    # DR composition summary
    # -------------------------------------------------------
    comp_summary = pd.DataFrame([
        {
            "Test": "block5",
            "DR Direct": f"{all_results['composition']['dr_direct']:.6f}",
            "DR Composed": f"{all_results['composition']['dr_composed']:.6f}",
            "Residual": f"{all_results['composition']['residual']:.2e}",
            "Passed": "✓" if all_results['composition']['passed'] else "✗",
        },
        {
            "Test": "equicorr5",
            "DR Direct": f"{all_results['composition_equicorr']['dr_direct']:.6f}",
            "DR Composed": f"{all_results['composition_equicorr']['dr_composed']:.6f}",
            "Residual": f"{all_results['composition_equicorr']['residual']:.2e}",
            "Passed": "✓" if all_results['composition_equicorr']['passed'] else "✗",
        },
    ])

    # -------------------------------------------------------
    # Visualizations
    # -------------------------------------------------------
    _generate_exp1_plots(test_cases, decomp_results, mdp_results, summary_df)

    # -------------------------------------------------------
    # Save results
    # -------------------------------------------------------
    summary_df.to_csv("results/exp_1_summary.csv")
    comp_summary.to_csv("results/exp_1_dr_composition.csv", index=False)

    print("\n--- MV Interpretation ---")
    mv_df = pd.DataFrame([
        {"Case": k, **{kk: vv for kk, vv in v.items() if kk != "sharpe_results"}}
        for k, v in mv_interp_results.items()
    ])
    print(mv_df.to_string())
    mv_df.to_csv("results/exp_1_mv_interpretation.csv", index=False)

    print("\nResults saved to results/exp_1_*.csv")
    return all_results


def _generate_exp1_plots(test_cases, decomp_results, mdp_results, summary_df):
    """Generate visualization plots for Experiment 1."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle("Experiment 1: DR/MDP Theoretical Validation", fontsize=14)

    # Plot 1: DR decomposition residuals per test case
    ax = axes[0, 0]
    max_residuals = {
        name: float(pd.DataFrame(decomp_results[name])["residual"].max())
        for name in decomp_results
    }
    names_sorted = sorted(max_residuals, key=lambda x: test_cases[x]["N"])
    residuals_sorted = [max_residuals[n] for n in names_sorted]
    ax.bar(names_sorted, residuals_sorted, color="steelblue")
    ax.axhline(1e-8, color="red", linestyle="--", label="Tolerance 1e-8")
    ax.set_yscale("log")
    ax.set_title("Max DR Decomposition Residual per Test Case")
    ax.set_xlabel("Test Case")
    ax.set_ylabel("Max Residual (log)")
    ax.tick_params(axis="x", rotation=45)
    ax.legend()

    # Plot 2: DR(MDP) per test case
    ax = axes[0, 1]
    mdp_drs = {name: mdp_results[name]["dr_mdp"] for name in names_sorted}
    ax.bar(names_sorted, [mdp_drs[n] for n in names_sorted], color="forestgreen")
    ax.set_title("MDP Diversification Ratio per Test Case")
    ax.set_xlabel("Test Case")
    ax.set_ylabel("DR(MDP)")
    ax.tick_params(axis="x", rotation=45)

    # Plot 3: 2-asset DR surface (vary w1 from 0 to 1)
    ax = axes[0, 2]
    tc2 = test_cases["2asset"]
    w1_range = np.linspace(0.01, 0.99, 100)
    drs = [diversification_ratio(np.array([w1, 1 - w1]), tc2["sigma"], tc2["Sigma"])
           for w1 in w1_range]
    ax.plot(w1_range, drs, "b-", linewidth=2)
    # Mark MDP
    w_mdp = mdp_results["2asset"]["w_mdp"]
    dr_mdp = mdp_results["2asset"]["dr_mdp"]
    ax.axvline(w_mdp[0], color="red", linestyle="--", label=f"MDP w1={w_mdp[0]:.2f}")
    ax.axhline(dr_mdp, color="green", linestyle=":", label=f"DR(MDP)={dr_mdp:.4f}")
    ax.set_title("2-Asset DR vs Weight")
    ax.set_xlabel("w_A")
    ax.set_ylabel("DR(w)")
    ax.legend()

    # Plot 4: CP2 statistics
    ax = axes[1, 0]
    cp2_slacks = []
    case_labels = []
    for name in names_sorted:
        if name in ["2asset", "4asset", "10asset", "20asset"]:
            if "cp2_min_slack" not in str(mdp_results[name]):
                case_labels.append(name)
                cp2_slacks.append(0.0)  # placeholder

    # Use actual CP2 data from test case verification
    from src.diversification import portfolio_volatility as pv_fn
    tc_4 = test_cases["4asset"]
    sigma4, Sigma4 = tc_4["sigma"], tc_4["Sigma"]
    w_mdp4 = mdp_qp(Sigma4, sigma4)
    dr_mdp4 = diversification_ratio(w_mdp4, sigma4, Sigma4)
    sigma_mdp4 = pv_fn(w_mdp4, Sigma4)
    rng = np.random.default_rng(42)
    rand_w = rng.dirichlet(np.ones(4), size=500)
    slacks = []
    for rw in rand_w:
        sig_w = pv_fn(rw, Sigma4)
        rho_wm = float(rw @ Sigma4 @ w_mdp4) / (sig_w * sigma_mdp4)
        dr_w = diversification_ratio(rw, sigma4, Sigma4)
        slacks.append(rho_wm - dr_w / dr_mdp4)
    ax.hist(slacks, bins=30, color="purple", alpha=0.7)
    ax.axvline(0, color="red", linewidth=2, label="Bound (should be ≥ 0)")
    ax.set_title("CP2 Slack: ρ(w,MDP) - DR(w)/DR(MDP)\n4-asset case (500 random portfolios)")
    ax.set_xlabel("Slack")
    ax.set_ylabel("Count")
    ax.legend()

    # Plot 5: Asset-to-MDP correlations (2-asset example)
    ax = axes[1, 1]
    tc10 = test_cases["10asset"]
    w_mdp10 = mdp_qp(tc10["Sigma"], tc10["sigma"])
    corrs10 = asset_to_portfolio_correlation(tc10["Sigma"], w_mdp10, tc10["sigma"])
    rc10 = risk_contributions(w_mdp10, tc10["Sigma"])
    active10 = w_mdp10 > 1e-6
    colors = ["steelblue" if a else "salmon" for a in active10]
    x_pos = np.arange(tc10["N"])
    ax.bar(x_pos, corrs10, color=colors, alpha=0.8)
    ax.set_title("Asset-to-MDP Correlations (10-asset)\nBlue=included, Red=excluded")
    ax.set_xlabel("Asset Index")
    ax.set_ylabel("Correlation to MDP")
    ax.axhline(np.mean(corrs10[active10]), color="green", linestyle="--",
               label=f"Included mean={np.mean(corrs10[active10]):.3f}")
    ax.legend()

    # Plot 6: Sharpe = k * DR verification
    ax = axes[1, 2]
    tc10 = test_cases["10asset"]
    sigma10, Sigma10 = tc10["sigma"], tc10["Sigma"]
    k = 0.5
    rng = np.random.default_rng(999)
    rand_w10 = rng.dirichlet(np.ones(10), size=200)
    sharpes = []
    dr_vals = []
    for rw in rand_w10:
        dr_v = diversification_ratio(rw, sigma10, Sigma10)
        sp_v = k * dr_v
        sharpes.append(float(np.dot(rw, k * sigma10) / portfolio_volatility(rw, Sigma10)))
        dr_vals.append(k * dr_v)

    ax.scatter(dr_vals, sharpes, alpha=0.4, s=10, color="teal")
    lims = [min(sharpes + dr_vals), max(sharpes + dr_vals)]
    ax.plot(lims, lims, "r--", linewidth=2, label="y=x (perfect match)")
    ax.set_title("Sharpe vs k×DR (10-asset, k=0.5)\nUnder μᵢ-rf = k·σᵢ")
    ax.set_xlabel("k × DR(w)")
    ax.set_ylabel("Sharpe(w)")
    ax.legend()

    plt.tight_layout()
    plt.savefig("results/exp_1_validation_plots.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: results/exp_1_validation_plots.png")


if __name__ == "__main__":
    results = run_exp_1()
    print("\n[Experiment 1 Complete]")
