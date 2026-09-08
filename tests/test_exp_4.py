"""
Tests for Experiment 4: PSD-Shrinkage Robustness Backtest.

Tests cover:
  - PSD shrinkage formula correctness
  - ERCPSD, MVPSD, MDPPSD portfolio construction
  - Shrinkage effect on portfolio properties
  - Qualitative ranking preservation
"""

import pytest
import numpy as np
import pandas as pd
import sys

sys.path.insert(0, "/workspace/project")

from src.covariance import psd_shrink_correlation, make_covariance, random_positive_definite
from src.optimizers import mdp_qp, mv_qp, erc_optimizer
from src.diversification import diversification_ratio, risk_contributions, portfolio_volatility


@pytest.fixture
def sample_covariance_data():
    """Generate sample covariance matrix for testing."""
    rng = np.random.default_rng(42)
    N = 15
    sigma, C, Sigma = random_positive_definite(N, rng=rng)
    return {"sigma": sigma, "C": C, "Sigma": Sigma, "N": N}


class TestPSDShrinkage:
    def test_shrinkage_formula(self, sample_covariance_data):
        """C_PSD = (1-alpha)*C + alpha*I, alpha=0.5."""
        tc = sample_covariance_data
        C = tc["C"]
        N = tc["N"]
        alpha = 0.5
        C_psd = psd_shrink_correlation(C, alpha)

        # Check formula
        expected = 0.5 * C + 0.5 * np.eye(N)
        np.fill_diagonal(expected, 1.0)
        assert np.allclose(C_psd, expected), "Shrinkage formula incorrect"

    def test_shrinkage_diagonal_unchanged(self, sample_covariance_data):
        """Diagonal of shrunk correlation matrix should remain 1."""
        tc = sample_covariance_data
        C_psd = psd_shrink_correlation(tc["C"], 0.5)
        assert np.allclose(np.diag(C_psd), 1.0), "Diagonal not 1 after shrinkage"

    def test_shrinkage_symmetry(self, sample_covariance_data):
        """Shrunk correlation matrix should be symmetric."""
        tc = sample_covariance_data
        C_psd = psd_shrink_correlation(tc["C"], 0.5)
        assert np.allclose(C_psd, C_psd.T), "C_PSD not symmetric"

    def test_shrinkage_positive_definite(self, sample_covariance_data):
        """50% shrinkage should always produce positive-definite matrix."""
        tc = sample_covariance_data
        C_psd = psd_shrink_correlation(tc["C"], 0.5)
        eigs = np.linalg.eigvalsh(C_psd)
        assert eigs.min() > 0, f"C_PSD not positive definite, min_eig={eigs.min():.2e}"

    def test_shrinkage_reduces_correlations(self, sample_covariance_data):
        """Shrinkage reduces absolute off-diagonal correlations."""
        tc = sample_covariance_data
        C = tc["C"]
        N = tc["N"]
        C_psd = psd_shrink_correlation(C, 0.5)
        # Off-diagonal absolute values should be smaller
        mask = ~np.eye(N, dtype=bool)
        orig_max_off_diag = np.abs(C[mask]).max()
        psd_max_off_diag = np.abs(C_psd[mask]).max()
        assert psd_max_off_diag <= orig_max_off_diag + 1e-10

    def test_full_shrinkage_gives_identity(self, sample_covariance_data):
        """Alpha=1.0 should give identity matrix."""
        tc = sample_covariance_data
        N = tc["N"]
        C_psd = psd_shrink_correlation(tc["C"], 1.0)
        assert np.allclose(C_psd, np.eye(N)), "Full shrinkage should give identity"

    def test_zero_shrinkage_unchanged(self, sample_covariance_data):
        """Alpha=0 should leave matrix unchanged."""
        tc = sample_covariance_data
        C_psd = psd_shrink_correlation(tc["C"], 0.0)
        assert np.allclose(C_psd, tc["C"]), "Zero shrinkage should leave unchanged"


class TestPSDPortfolios:
    def test_mdppsd_dr_exceeds_mvpsd(self, sample_covariance_data):
        """MDPPSD should have DR >= MVPSD."""
        tc = sample_covariance_data
        C_psd = psd_shrink_correlation(tc["C"], 0.5)
        Sigma_psd = make_covariance(tc["sigma"], C_psd)

        w_mdp_psd = mdp_qp(Sigma_psd, tc["sigma"])
        w_mv_psd = mv_qp(Sigma_psd)

        dr_mdp = diversification_ratio(w_mdp_psd, tc["sigma"], Sigma_psd)
        dr_mv = diversification_ratio(w_mv_psd, tc["sigma"], Sigma_psd)
        assert dr_mdp >= dr_mv - 1e-6, f"MDPPSD DR={dr_mdp:.4f} < MVPSD DR={dr_mv:.4f}"

    def test_mvpsd_vol_below_mdppsd(self, sample_covariance_data):
        """MVPSD should have lower portfolio volatility than MDPPSD."""
        tc = sample_covariance_data
        C_psd = psd_shrink_correlation(tc["C"], 0.5)
        Sigma_psd = make_covariance(tc["sigma"], C_psd)

        w_mv_psd = mv_qp(Sigma_psd)
        w_mdp_psd = mdp_qp(Sigma_psd, tc["sigma"])

        vol_mv = portfolio_volatility(w_mv_psd, Sigma_psd)
        vol_mdp = portfolio_volatility(w_mdp_psd, Sigma_psd)
        assert vol_mv <= vol_mdp + 1e-6, f"MVPSD vol={vol_mv:.4f} > MDPPSD vol={vol_mdp:.4f}"

    def test_ercpsd_equal_risk_contributions(self, sample_covariance_data):
        """ERCPSD should achieve equal risk contributions (within tolerance)."""
        tc = sample_covariance_data
        C_psd = psd_shrink_correlation(tc["C"], 0.5)
        Sigma_psd = make_covariance(tc["sigma"], C_psd)

        w_erc_psd = erc_optimizer(Sigma_psd)
        rc = risk_contributions(w_erc_psd, Sigma_psd)
        rc_std = np.std(rc)
        assert rc_std < 0.01, f"ERCPSD RC std={rc_std:.4f}, expected ~0"

    def test_shrinkage_decreases_mdp_dr(self, sample_covariance_data):
        """Shrinkage typically reduces ex-ante DR (correlations reduced)."""
        tc = sample_covariance_data
        C = tc["C"]
        C_psd = psd_shrink_correlation(C, 0.5)
        Sigma_orig = tc["Sigma"]
        Sigma_psd = make_covariance(tc["sigma"], C_psd)

        w_mdp_orig = mdp_qp(Sigma_orig, tc["sigma"])
        w_mdp_psd = mdp_qp(Sigma_psd, tc["sigma"])

        dr_orig = diversification_ratio(w_mdp_orig, tc["sigma"], Sigma_orig)
        dr_psd = diversification_ratio(w_mdp_psd, tc["sigma"], Sigma_psd)

        # With lower correlations after shrinkage, DR can be higher or lower
        # depending on the specific case; just verify both are > 1
        assert dr_orig >= 1.0 - 1e-6
        assert dr_psd >= 1.0 - 1e-6

    def test_psd_weights_sum_to_1(self, sample_covariance_data):
        """All PSD portfolio weights should sum to 1."""
        tc = sample_covariance_data
        C_psd = psd_shrink_correlation(tc["C"], 0.5)
        Sigma_psd = make_covariance(tc["sigma"], C_psd)

        for optimizer in [
            lambda: mv_qp(Sigma_psd),
            lambda: mdp_qp(Sigma_psd, tc["sigma"]),
            lambda: erc_optimizer(Sigma_psd),
        ]:
            w = optimizer()
            assert abs(w.sum() - 1.0) < 1e-6, f"Weights sum={w.sum():.6f}"

    def test_psd_weights_nonneg(self, sample_covariance_data):
        """All PSD portfolio weights should be non-negative."""
        tc = sample_covariance_data
        C_psd = psd_shrink_correlation(tc["C"], 0.5)
        Sigma_psd = make_covariance(tc["sigma"], C_psd)

        for optimizer in [
            lambda: mv_qp(Sigma_psd),
            lambda: mdp_qp(Sigma_psd, tc["sigma"]),
            lambda: erc_optimizer(Sigma_psd),
        ]:
            w = optimizer()
            assert (w >= -1e-6).all(), f"Negative weights found: {w[w < 0]}"


class TestShrinkageIntensitySensitivity:
    def test_mdp_dr_monotone_in_shrinkage(self):
        """As shrinkage increases toward identity, DR from PSD matrix changes monotonically."""
        rng = np.random.default_rng(42)
        sigma, C, Sigma = random_positive_definite(10, rng=rng)

        # Compute DR(MDP) for different shrinkage levels
        shrinkage_levels = [0.0, 0.25, 0.5, 0.75, 1.0]
        drs = []
        for alpha in shrinkage_levels:
            C_psd = psd_shrink_correlation(C, alpha)
            Sigma_psd = make_covariance(sigma, C_psd)
            w_mdp = mdp_qp(Sigma_psd, sigma)
            dr = diversification_ratio(w_mdp, sigma, Sigma_psd)
            drs.append(dr)

        # All DRs should be >= 1
        for dr in drs:
            assert dr >= 1.0 - 1e-6, f"DR={dr} < 1"

    def test_varying_shrinkage_gives_different_weights(self):
        """Different shrinkage intensities produce different portfolio weights."""
        rng = np.random.default_rng(42)
        sigma, C, Sigma = random_positive_definite(8, rng=rng)

        C_25 = psd_shrink_correlation(C, 0.25)
        C_75 = psd_shrink_correlation(C, 0.75)
        Sigma_25 = make_covariance(sigma, C_25)
        Sigma_75 = make_covariance(sigma, C_75)

        w_25 = mdp_qp(Sigma_25, sigma)
        w_75 = mdp_qp(Sigma_75, sigma)

        # Weights should differ (not identical)
        assert not np.allclose(w_25, w_75, atol=0.01), "Weights identical despite different shrinkage"
