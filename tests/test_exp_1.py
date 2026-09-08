"""
Tests for Experiment 1: Theoretical DR/MDP replication.

Tests cover:
  - DR formula correctness
  - DR decomposition identity
  - DR composition formula
  - MDP optimization via QP
  - KKT conditions
  - Core Property 1 and 2
  - Homogeneous MV interpretation
"""

import pytest
import numpy as np
import sys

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


# ============================================================
# Test fixtures
# ============================================================

@pytest.fixture
def two_asset_case():
    """Paper's two-asset example: sigma=[20%,10%], rho=50%."""
    sigma = np.array([0.20, 0.10])
    C = np.array([[1.0, 0.5], [0.5, 1.0]])
    Sigma = make_covariance(sigma, C)
    return {"sigma": sigma, "C": C, "Sigma": Sigma, "N": 2}


@pytest.fixture
def four_asset_case():
    """Random positive-definite 4-asset case."""
    rng = np.random.default_rng(42)
    sigma, C, Sigma = random_positive_definite(4, rng=rng)
    return {"sigma": sigma, "C": C, "Sigma": Sigma, "N": 4}


@pytest.fixture
def ten_asset_case():
    """Random positive-definite 10-asset case."""
    rng = np.random.default_rng(99)
    sigma, C, Sigma = random_positive_definite(10, rng=rng)
    return {"sigma": sigma, "C": C, "Sigma": Sigma, "N": 10}


@pytest.fixture
def diagonal_case():
    """Diagonal covariance (no correlations)."""
    sigma = np.array([0.10, 0.15, 0.20, 0.25])
    C = np.eye(4)
    Sigma = make_covariance(sigma, C)
    return {"sigma": sigma, "C": C, "Sigma": Sigma, "N": 4}


# ============================================================
# DR formula tests
# ============================================================

class TestDRFormula:
    def test_dr_geq_1(self, two_asset_case):
        """DR >= 1 for all valid long-only portfolios."""
        tc = two_asset_case
        for w1 in [0.1, 0.3, 0.5, 0.7, 0.9]:
            w = np.array([w1, 1 - w1])
            dr = diversification_ratio(w, tc["sigma"], tc["Sigma"])
            assert dr >= 1.0 - 1e-10, f"DR={dr} < 1 for w={w}"

    def test_dr_eq_1_single_asset(self, two_asset_case):
        """DR = 1 for single-asset portfolios."""
        tc = two_asset_case
        for i in range(tc["N"]):
            w = np.eye(tc["N"])[i]
            dr = diversification_ratio(w, tc["sigma"], tc["Sigma"])
            assert abs(dr - 1.0) < 1e-8, f"DR={dr} != 1 for single asset {i}"

    def test_dr_formula_components(self, two_asset_case):
        """DR(w) = weighted_avg_vol(w) / portfolio_vol(w)."""
        tc = two_asset_case
        w = np.array([0.4, 0.6])
        wav = weighted_average_volatility(w, tc["sigma"])
        pv = portfolio_volatility(w, tc["Sigma"])
        dr_formula = wav / pv
        dr_direct = diversification_ratio(w, tc["sigma"], tc["Sigma"])
        assert abs(dr_formula - dr_direct) < 1e-12

    def test_dr_ew_two_asset_known(self, two_asset_case):
        """Verify 2-asset EW DR against analytically computed value."""
        tc = two_asset_case
        w = np.array([0.5, 0.5])
        sigma = tc["sigma"]
        Sigma = tc["Sigma"]
        # Compute manually
        wav = 0.5 * 0.20 + 0.5 * 0.10  # = 0.15
        var = w @ Sigma @ w  # = 0.25*0.04 + 2*0.5*0.5*0.01 + 0.25*0.01
        pv = np.sqrt(var)
        dr_expected = wav / pv
        dr_computed = diversification_ratio(w, sigma, Sigma)
        assert abs(dr_computed - dr_expected) < 1e-12

    def test_dr_mdp_maximizes_over_random_portfolios(self, four_asset_case):
        """MDP should have higher DR than random long-only portfolios."""
        tc = four_asset_case
        w_mdp = mdp_qp(tc["Sigma"], tc["sigma"])
        dr_mdp = diversification_ratio(w_mdp, tc["sigma"], tc["Sigma"])

        rng = np.random.default_rng(7)
        rand_portfolios = rng.dirichlet(np.ones(tc["N"]), size=500)
        for rw in rand_portfolios:
            dr_rand = diversification_ratio(rw, tc["sigma"], tc["Sigma"])
            assert dr_rand <= dr_mdp + 1e-7, (
                f"Random portfolio has DR={dr_rand:.6f} > DR(MDP)={dr_mdp:.6f}"
            )

    def test_dr_range(self, ten_asset_case):
        """DR should be in [1, N] for all valid portfolios."""
        tc = ten_asset_case
        rng = np.random.default_rng(33)
        for _ in range(100):
            w = rng.dirichlet(np.ones(tc["N"]))
            dr = diversification_ratio(w, tc["sigma"], tc["Sigma"])
            assert 1.0 - 1e-8 <= dr <= tc["N"] + 1e-6, f"DR={dr} out of [1, N]"


# ============================================================
# DR decomposition tests
# ============================================================

class TestDRDecomposition:
    def test_decomposition_2asset(self, two_asset_case):
        """DR(w) = [rho(w)(1-CR(w)) + CR(w)]^(-1/2) for 2-asset."""
        tc = two_asset_case
        for w1 in [0.1, 0.3, 0.5, 0.7, 0.9]:
            w = np.array([w1, 1 - w1])
            res = dr_decomposition_check(w, tc["sigma"], tc["C"], tc["Sigma"], atol=1e-10)
            assert res["passed"], (
                f"Decomposition failed for w={w}: "
                f"residual={res['residual']:.2e}"
            )

    def test_decomposition_random_cases(self, four_asset_case, ten_asset_case):
        """Decomposition holds for random portfolios in 4 and 10 asset cases."""
        for tc in [four_asset_case, ten_asset_case]:
            rng = np.random.default_rng(42)
            for _ in range(20):
                w = rng.dirichlet(np.ones(tc["N"]))
                res = dr_decomposition_check(w, tc["sigma"], tc["C"], tc["Sigma"], atol=1e-8)
                assert res["passed"], (
                    f"Decomp failed for N={tc['N']}: residual={res['residual']:.2e}"
                )

    def test_cr_bounds(self, four_asset_case):
        """Concentration ratio CR in [1/N, 1]."""
        tc = four_asset_case
        N = tc["N"]
        rng = np.random.default_rng(5)
        for _ in range(50):
            w = rng.dirichlet(np.ones(N))
            cr = concentration_ratio(w, tc["sigma"])
            assert 1 / N - 1e-10 <= cr <= 1 + 1e-10, f"CR={cr} out of [1/N, 1]"

    def test_wac_bounds(self, four_asset_case):
        """Weighted average correlation in [min_rho, 1]."""
        tc = four_asset_case
        rng = np.random.default_rng(77)
        for _ in range(50):
            w = rng.dirichlet(np.ones(tc["N"]))
            rho_w = weighted_average_correlation(w, tc["sigma"], tc["C"])
            assert rho_w <= 1 + 1e-10, f"WAC={rho_w} > 1"
            # For valid correlation matrices, minimum pairwise correlation >= -1
            assert rho_w >= -1 - 1e-10, f"WAC={rho_w} < -1"

    def test_decomposition_diagonal_case(self, diagonal_case):
        """For diagonal covariance, DR = 1/sqrt(CR) (rho=0)."""
        tc = diagonal_case
        w = ew_weights(tc["N"])
        res = dr_decomposition_check(w, tc["sigma"], tc["C"], tc["Sigma"], atol=1e-10)
        assert res["passed"]
        # For rho=0: DR = 1/sqrt(CR)
        cr = concentration_ratio(w, tc["sigma"])
        dr_expected = 1.0 / np.sqrt(cr)
        assert abs(res["dr_direct"] - dr_expected) < 1e-10


# ============================================================
# DR composition tests
# ============================================================

class TestDRComposition:
    def test_composition_block_case(self):
        """DR composition formula for block-structured covariance."""
        # Build 5-asset block covariance
        sigma = np.array([0.15, 0.20, 0.25, 0.10, 0.30])
        rho_within, rho_across = 0.7, 0.2
        C = rho_within * np.ones((5, 5)) + (1 - rho_within) * np.eye(5)
        C[3:, :3] = rho_across
        C[:3, 3:] = rho_across
        np.fill_diagonal(C, 1.0)
        Sigma = make_covariance(sigma, C)

        # Define sub-portfolios: block [0,1,2] and [3,4]
        theta_1 = np.array([1/3, 1/3, 1/3, 0, 0])
        theta_2 = np.array([0, 0, 0, 0.5, 0.5])
        top_weights = np.array([0.5, 0.5])
        w_combined = 0.5 * theta_1 + 0.5 * theta_2

        sub_sigma = np.array([
            portfolio_volatility(theta_1, Sigma),
            portfolio_volatility(theta_2, Sigma),
        ])
        sub_dr = np.array([
            diversification_ratio(theta_1, sigma, Sigma),
            diversification_ratio(theta_2, sigma, Sigma),
        ])

        comp = dr_composition(sub_sigma, sub_dr, top_weights, w_combined, Sigma)
        dr_direct = diversification_ratio(w_combined, sigma, Sigma)

        assert abs(dr_direct - comp["dr_composed"]) < 1e-8, (
            f"Composition residual={abs(dr_direct - comp['dr_composed']):.2e}"
        )

    def test_composition_single_block(self):
        """With one block = full portfolio, composition is trivially exact."""
        sigma = np.array([0.10, 0.20, 0.30])
        C = np.array([[1.0, 0.3, 0.2], [0.3, 1.0, 0.4], [0.2, 0.4, 1.0]])
        Sigma = make_covariance(sigma, C)
        w = np.array([1/3, 1/3, 1/3])
        sub_sigma = np.array([portfolio_volatility(w, Sigma)])
        sub_dr = np.array([diversification_ratio(w, sigma, Sigma)])
        top_w = np.array([1.0])
        comp = dr_composition(sub_sigma, sub_dr, top_w, w, Sigma)
        dr_direct = diversification_ratio(w, sigma, Sigma)
        assert abs(comp["dr_composed"] - dr_direct) < 1e-10


# ============================================================
# MDP optimization tests
# ============================================================

class TestMDPOptimization:
    def test_mdp_weights_sum_to_1(self, four_asset_case):
        """MDP weights sum to 1."""
        tc = four_asset_case
        w = mdp_qp(tc["Sigma"], tc["sigma"])
        assert abs(w.sum() - 1.0) < 1e-6

    def test_mdp_weights_nonneg(self, four_asset_case):
        """MDP weights are non-negative."""
        tc = four_asset_case
        w = mdp_qp(tc["Sigma"], tc["sigma"])
        assert (w >= -1e-6).all(), f"Negative weights: {w[w < 0]}"

    def test_mdp_dr_geq_ew(self, four_asset_case):
        """MDP DR >= EW DR (MDP is the optimizer)."""
        tc = four_asset_case
        w_mdp = mdp_qp(tc["Sigma"], tc["sigma"])
        w_ew = ew_weights(tc["N"])
        dr_mdp = diversification_ratio(w_mdp, tc["sigma"], tc["Sigma"])
        dr_ew = diversification_ratio(w_ew, tc["sigma"], tc["Sigma"])
        assert dr_mdp >= dr_ew - 1e-7

    def test_mdp_dr_geq_mv(self, four_asset_case):
        """MDP DR >= MV DR."""
        tc = four_asset_case
        w_mdp = mdp_qp(tc["Sigma"], tc["sigma"])
        w_mv = mv_qp(tc["Sigma"])
        dr_mdp = diversification_ratio(w_mdp, tc["sigma"], tc["Sigma"])
        dr_mv = diversification_ratio(w_mv, tc["sigma"], tc["Sigma"])
        assert dr_mdp >= dr_mv - 1e-7

    def test_mdp_two_asset_known(self, two_asset_case):
        """For paper's 2-asset case, MDP should match ERC result analytically."""
        tc = two_asset_case
        w_mdp = mdp_qp(tc["Sigma"], tc["sigma"])
        w_erc = erc_optimizer(tc["Sigma"])
        # In this 2-asset case, MDP and ERC should have same weights (both ~33/67)
        assert abs(w_mdp[0] - w_erc[0]) < 0.02, (
            f"MDP w_A={w_mdp[0]:.3f}, ERC w_A={w_erc[0]:.3f} should be similar in 2-asset"
        )

    def test_mdp_diagonal_case_known(self, diagonal_case):
        """For diagonal covariance, MDP is the minimum-vol asset (inverse-vol weights)."""
        tc = diagonal_case
        w_mdp = mdp_qp(tc["Sigma"], tc["sigma"])
        # For diagonal, MDP = max-DR = inverse-vol portfolio (Sharpe = k*DR = max)
        inv_vol = 1 / tc["sigma"]
        w_invvol = inv_vol / inv_vol.sum()
        # DR(MDP) should be >= DR(inv_vol)
        dr_mdp = diversification_ratio(w_mdp, tc["sigma"], tc["Sigma"])
        dr_invvol = diversification_ratio(w_invvol, tc["sigma"], tc["Sigma"])
        assert dr_mdp >= dr_invvol - 1e-6


# ============================================================
# KKT condition tests
# ============================================================

class TestKKTConditions:
    def test_kkt_stationarity(self, four_asset_case):
        """Sigma w_MDP = c * sigma + lambda, with lambda complementary."""
        tc = four_asset_case
        w_mdp = mdp_qp(tc["Sigma"], tc["sigma"])
        kkt = verify_mdp_kkt(w_mdp, tc["Sigma"], tc["sigma"], atol=1e-5)
        assert kkt["kkt_passed"], (
            f"KKT failed: residual={kkt['kkt_residual_active']:.2e}"
        )
        assert kkt["complementarity_ok"], "Complementary slackness violated"

    def test_kkt_lambda_nonneg_inactive(self, four_asset_case):
        """Lambda should be non-negative for excluded assets."""
        tc = four_asset_case
        w_mdp = mdp_qp(tc["Sigma"], tc["sigma"])
        kkt = verify_mdp_kkt(w_mdp, tc["Sigma"], tc["sigma"], atol=1e-4)
        # lambda_inactive_min should be >= -atol
        assert kkt["lambda_inactive_min"] >= -1e-4, (
            f"Lambda inactive min={kkt['lambda_inactive_min']:.4f} < 0"
        )

    def test_kkt_two_asset(self, two_asset_case):
        """KKT holds for 2-asset case (all assets typically included)."""
        tc = two_asset_case
        w_mdp = mdp_qp(tc["Sigma"], tc["sigma"])
        kkt = verify_mdp_kkt(w_mdp, tc["Sigma"], tc["sigma"], atol=1e-5)
        assert kkt["kkt_passed"]


# ============================================================
# Core Property 1 tests
# ============================================================

class TestCoreProperty1:
    def test_cp1_included_equal_corr(self, four_asset_case):
        """All included assets have equal correlation to MDP."""
        tc = four_asset_case
        w_mdp = mdp_qp(tc["Sigma"], tc["sigma"])
        corrs = asset_to_portfolio_correlation(tc["Sigma"], w_mdp, tc["sigma"])
        active = w_mdp > 1e-6
        if active.sum() > 1:
            corr_active = corrs[active]
            std_active = np.std(corr_active)
            assert std_active < 1e-5, (
                f"Included assets have varying correlation: std={std_active:.2e}"
            )

    def test_cp1_excluded_geq_included(self, four_asset_case):
        """Excluded assets have correlation to MDP >= included assets' correlation."""
        tc = four_asset_case
        w_mdp = mdp_qp(tc["Sigma"], tc["sigma"])
        corrs = asset_to_portfolio_correlation(tc["Sigma"], w_mdp, tc["sigma"])
        active = w_mdp > 1e-6
        inactive = ~active
        if inactive.any() and active.any():
            corr_active_mean = float(np.mean(corrs[active]))
            corr_inactive_min = float(np.min(corrs[inactive]))
            assert corr_inactive_min >= corr_active_mean - 1e-5, (
                f"Excluded min corr={corr_inactive_min:.4f} < "
                f"included mean corr={corr_active_mean:.4f}"
            )

    def test_cp1_all_included_for_2asset(self, two_asset_case):
        """In 2-asset case, both assets should be included in MDP."""
        tc = two_asset_case
        w_mdp = mdp_qp(tc["Sigma"], tc["sigma"])
        assert w_mdp[0] > 1e-6 and w_mdp[1] > 1e-6, "Both assets should be included"


# ============================================================
# Core Property 2 tests
# ============================================================

class TestCoreProperty2:
    def test_cp2_random_portfolios(self, four_asset_case):
        """rho(w, MDP) >= DR(w)/DR(MDP) for random long-only portfolios."""
        tc = four_asset_case
        w_mdp = mdp_qp(tc["Sigma"], tc["sigma"])
        dr_mdp = diversification_ratio(w_mdp, tc["sigma"], tc["Sigma"])
        sigma_mdp = portfolio_volatility(w_mdp, tc["Sigma"])

        rng = np.random.default_rng(123)
        violations = 0
        for _ in range(200):
            w = rng.dirichlet(np.ones(tc["N"]))
            sigma_w = portfolio_volatility(w, tc["Sigma"])
            rho_w_mdp = float(w @ tc["Sigma"] @ w_mdp) / (sigma_w * sigma_mdp)
            dr_w = diversification_ratio(w, tc["sigma"], tc["Sigma"])
            slack = rho_w_mdp - dr_w / dr_mdp
            if slack < -1e-8:
                violations += 1

        assert violations == 0, f"CP2 violated {violations} times out of 200"

    def test_cp2_specific_portfolios(self, two_asset_case):
        """CP2 holds for specific portfolios in 2-asset case."""
        tc = two_asset_case
        w_mdp = mdp_qp(tc["Sigma"], tc["sigma"])
        dr_mdp = diversification_ratio(w_mdp, tc["sigma"], tc["Sigma"])
        sigma_mdp = portfolio_volatility(w_mdp, tc["Sigma"])

        test_portfolios = [
            np.array([0.3, 0.7]),
            np.array([0.6, 0.4]),
            np.array([0.1, 0.9]),
        ]
        for w in test_portfolios:
            sigma_w = portfolio_volatility(w, tc["Sigma"])
            rho_w_mdp = float(w @ tc["Sigma"] @ w_mdp) / (sigma_w * sigma_mdp)
            dr_w = diversification_ratio(w, tc["sigma"], tc["Sigma"])
            slack = rho_w_mdp - dr_w / dr_mdp
            assert slack >= -1e-8, f"CP2 violated for w={w}: slack={slack:.2e}"


# ============================================================
# MV interpretation tests
# ============================================================

class TestMVInterpretation:
    def test_sharpe_eq_k_times_dr(self, four_asset_case):
        """Under mu_i - rf = k*sigma_i, Sharpe(w) = k * DR(w) for all w."""
        tc = four_asset_case
        k = 0.5
        mu_excess = k * tc["sigma"]

        rng = np.random.default_rng(42)
        for _ in range(50):
            w = rng.dirichlet(np.ones(tc["N"]))
            port_mu = float(w @ mu_excess)
            sigma_w = portfolio_volatility(w, tc["Sigma"])
            sharpe = port_mu / sigma_w
            dr_w = diversification_ratio(w, tc["sigma"], tc["Sigma"])
            expected_sharpe = k * dr_w
            assert abs(sharpe - expected_sharpe) < 1e-10, (
                f"Sharpe={sharpe:.8f} != k*DR={expected_sharpe:.8f}"
            )

    def test_mdp_maximizes_sharpe_when_mu_prop_sigma(self, four_asset_case):
        """MDP should maximize Sharpe under the proportional mu assumption."""
        tc = four_asset_case
        k = 0.5
        mu_excess = k * tc["sigma"]
        w_mdp = mdp_qp(tc["Sigma"], tc["sigma"])
        sharpe_mdp = float(w_mdp @ mu_excess) / portfolio_volatility(w_mdp, tc["Sigma"])

        rng = np.random.default_rng(77)
        for _ in range(200):
            w = rng.dirichlet(np.ones(tc["N"]))
            sharpe_w = float(w @ mu_excess) / portfolio_volatility(w, tc["Sigma"])
            assert sharpe_w <= sharpe_mdp + 1e-6, (
                f"Random portfolio Sharpe={sharpe_w:.6f} > MDP Sharpe={sharpe_mdp:.6f}"
            )

    def test_asset_pricing_relation(self, four_asset_case):
        """E(r_i)-rf = corr(i,MDP)*(sigma_i/sigma_MDP)*(E(r_MDP)-rf) holds."""
        tc = four_asset_case
        k = 0.5
        mu_excess = k * tc["sigma"]  # LHS
        w_mdp = mdp_qp(tc["Sigma"], tc["sigma"])
        sigma_mdp = portfolio_volatility(w_mdp, tc["Sigma"])
        corrs = asset_to_portfolio_correlation(tc["Sigma"], w_mdp, tc["sigma"])
        wav_mdp = weighted_average_volatility(w_mdp, tc["sigma"])
        er_mdp = k * wav_mdp  # E(r_MDP) - rf

        # RHS: corr(i,MDP) * (sigma_i/sigma_MDP) * er_MDP
        rhs = corrs * (tc["sigma"] / sigma_mdp) * er_mdp
        residuals = np.abs(mu_excess - rhs)
        assert np.max(residuals) < 1e-6, (
            f"Asset pricing residual max={np.max(residuals):.2e}"
        )


# ============================================================
# Edge case tests
# ============================================================

class TestEdgeCases:
    def test_single_asset_portfolio(self):
        """Single-asset portfolio: DR=1, RC=1, portfolio_vol=sigma."""
        sigma = np.array([0.20])
        C = np.array([[1.0]])
        Sigma = make_covariance(sigma, C)
        w = np.array([1.0])
        assert abs(portfolio_volatility(w, Sigma) - 0.20) < 1e-12
        assert abs(diversification_ratio(w, sigma, Sigma) - 1.0) < 1e-12
        assert abs(risk_contributions(w, Sigma)[0] - 1.0) < 1e-12

    def test_equicorrelation_dr(self):
        """For equicorrelation, DR analytical formula holds."""
        N = 5
        rho = 0.4
        sigma = np.ones(N) * 0.20  # equal vols for simplicity
        C = rho * np.ones((N, N)) + (1 - rho) * np.eye(N)
        Sigma = make_covariance(sigma, C)
        w = ew_weights(N)
        dr_computed = diversification_ratio(w, sigma, Sigma)
        # Analytical: for equal-vol equicorr, DR = 1 / sqrt(rho + (1-rho)/N)
        dr_analytical = 1 / np.sqrt(rho + (1 - rho) / N)
        assert abs(dr_computed - dr_analytical) < 1e-10, (
            f"Computed={dr_computed:.6f}, Analytical={dr_analytical:.6f}"
        )

    def test_extreme_correlation(self):
        """DR = 1 when all assets are perfectly correlated."""
        N = 3
        sigma = np.array([0.10, 0.20, 0.30])
        # Perfect correlation => same direction => can't diversify
        # But perfect correlation makes the matrix singular; use near-perfect
        C = 0.9999 * np.ones((N, N)) + 0.0001 * np.eye(N)
        Sigma = make_covariance(sigma, C)
        w = ew_weights(N)
        dr = diversification_ratio(w, sigma, Sigma)
        # With near-perfect correlation, DR should be close to 1
        assert dr < 1.05, f"DR={dr} should be close to 1 for near-perfect correlation"

    def test_covariance_psd_for_random(self):
        """Random positive-definite Sigma should have all positive eigenvalues."""
        rng = np.random.default_rng(42)
        for N in [3, 5, 10, 20]:
            sigma, C, Sigma = random_positive_definite(N, rng=rng)
            val = validate_covariance(Sigma)
            assert val["psd"], f"N={N}: Sigma not PSD, min_eig={val['min_eigenvalue']}"
            assert val["symmetric"], f"N={N}: Sigma not symmetric"

    def test_risk_contributions_sum_to_1(self, four_asset_case):
        """Risk contributions must sum to exactly 1."""
        tc = four_asset_case
        rng = np.random.default_rng(5)
        for _ in range(50):
            w = rng.dirichlet(np.ones(tc["N"]))
            rc = risk_contributions(w, tc["Sigma"])
            assert abs(rc.sum() - 1.0) < 1e-10, f"RC sum={rc.sum()} != 1"

    def test_cr_eq_1_for_single_asset(self):
        """CR = 1 for a single-asset portfolio."""
        sigma = np.array([0.20, 0.15])
        w = np.array([1.0, 0.0])
        cr = concentration_ratio(w, sigma)
        assert abs(cr - 1.0) < 1e-12

    def test_cr_min_for_equal_vol_ew(self):
        """CR = 1/N for equal-vol assets and EW portfolio."""
        N = 4
        sigma = np.ones(N) * 0.20
        w = ew_weights(N)
        cr = concentration_ratio(w, sigma)
        assert abs(cr - 1 / N) < 1e-10, f"CR={cr} != 1/N={1/N}"
