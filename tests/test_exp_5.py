"""
Tests for Experiment 5: Fama-French Three-Factor Regression.

Tests cover:
  - OLS regression setup and execution
  - Alpha computation and annualization
  - Qualitative regression result verification
  - Factor series construction
"""

import pytest
import numpy as np
import pandas as pd
import sys

sys.path.insert(0, "/workspace/project")

from src.factor_model import (
    run_factor_regression,
    annualize_monthly_alpha,
    make_summary_table,
    construct_smb_proxy,
    construct_hml_proxy,
    align_monthly_series,
)


# ============================================================
# Test fixtures
# ============================================================

@pytest.fixture
def synthetic_monthly_data():
    """Synthetic monthly returns and factors for regression testing."""
    np.random.seed(42)
    T = 144  # 12 years
    dates = pd.date_range("1999-01-31", periods=T, freq="ME")

    # Synthetic factors — create with date index directly to avoid reindex NaN
    mkt_vals = np.random.normal(0.005, 0.04, T)
    smb_vals = np.random.normal(0.001, 0.02, T)
    hml_vals = np.random.normal(0.001, 0.02, T)

    # Generate portfolio returns with known factor exposures
    alpha = 0.002  # Monthly alpha
    beta_mkt, beta_smb, beta_hml = 0.7, 0.3, 0.2
    eps = np.random.normal(0, 0.01, T)
    port_vals = alpha + beta_mkt * mkt_vals + beta_smb * smb_vals + beta_hml * hml_vals + eps

    # Use .values (numpy arrays) when building the DataFrame so the
    # DatetimeIndex is assigned cleanly without pandas reindexing the arrays.
    factors = pd.DataFrame(
        {"MKT": mkt_vals, "SMB": smb_vals, "HML": hml_vals}, index=dates
    )
    portfolio_excess = pd.Series(port_vals, index=dates, name="PORT")

    return {
        "factors": factors,
        "portfolio_excess": portfolio_excess,
        "true_alpha": alpha,
        "true_betas": {"MKT": beta_mkt, "SMB": beta_smb, "HML": beta_hml},
        "T": T,
    }


# ============================================================
# Regression tests
# ============================================================

class TestFactorRegression:
    def test_regression_returns_expected_keys(self, synthetic_monthly_data):
        """run_factor_regression returns alpha, betas, t-stats, R2."""
        d = synthetic_monthly_data
        result = run_factor_regression(d["portfolio_excess"], d["factors"])
        required_keys = {"alpha", "alpha_annualized", "betas", "t_stats", "r_squared", "residuals"}
        assert required_keys.issubset(set(result.keys())), (
            f"Missing keys: {required_keys - set(result.keys())}"
        )

    def test_regression_recovers_known_alpha(self, synthetic_monthly_data):
        """OLS should recover approximately known monthly alpha."""
        d = synthetic_monthly_data
        result = run_factor_regression(d["portfolio_excess"], d["factors"])
        # Allow larger tolerance for small T
        assert abs(result["alpha"] - d["true_alpha"]) < 0.003, (
            f"Recovered alpha={result['alpha']:.4f}, expected ~{d['true_alpha']:.4f}"
        )

    def test_regression_recovers_known_betas(self, synthetic_monthly_data):
        """OLS should recover approximately known factor betas."""
        d = synthetic_monthly_data
        result = run_factor_regression(d["portfolio_excess"], d["factors"])
        for factor, true_val in d["true_betas"].items():
            recovered = result["betas"][factor]
            assert abs(recovered - true_val) < 0.15, (
                f"Beta[{factor}]={recovered:.3f}, expected ~{true_val:.3f}"
            )

    def test_r_squared_range(self, synthetic_monthly_data):
        """R² should be between 0 and 1."""
        d = synthetic_monthly_data
        result = run_factor_regression(d["portfolio_excess"], d["factors"])
        assert 0 <= result["r_squared"] <= 1.0, f"R²={result['r_squared']} out of [0,1]"

    def test_high_r_squared_for_well_explained_portfolio(self, synthetic_monthly_data):
        """Portfolio well-explained by factors should have high R²."""
        d = synthetic_monthly_data
        # Create a portfolio that is almost entirely explained by MKT
        mkt = d["factors"]["MKT"]
        well_explained = 0.9 * mkt + 0.0001 * pd.Series(
            np.random.normal(0, 0.001, len(mkt)), index=mkt.index
        )
        result = run_factor_regression(well_explained, d["factors"])
        assert result["r_squared"] > 0.95, f"R²={result['r_squared']:.3f} should be > 0.95"

    def test_t_statistics_direction(self, synthetic_monthly_data):
        """Large positive betas should have large positive t-statistics."""
        d = synthetic_monthly_data
        result = run_factor_regression(d["portfolio_excess"], d["factors"])
        # MKT beta is 0.7, should have t-stat >> 0
        t_mkt = result["t_stats"]["MKT"]
        assert t_mkt > 2.0, f"t(MKT)={t_mkt:.2f} should be > 2 for strong signal"

    def test_residuals_shape(self, synthetic_monthly_data):
        """Residuals should have same length as input."""
        d = synthetic_monthly_data
        result = run_factor_regression(d["portfolio_excess"], d["factors"])
        assert len(result["residuals"]) == d["T"]


# ============================================================
# Alpha annualization tests
# ============================================================

class TestAlphaAnnualization:
    def test_annualize_zero_alpha(self):
        """Zero monthly alpha → zero annual alpha."""
        ann = annualize_monthly_alpha(0.0)
        assert abs(ann) < 1e-10

    def test_annualize_positive_alpha(self):
        """Positive monthly alpha → larger positive annual alpha (compounding)."""
        monthly_alpha = 0.002  # 0.2% per month
        ann = annualize_monthly_alpha(monthly_alpha)
        expected = (1 + monthly_alpha) ** 12 - 1
        assert abs(ann - expected) < 1e-10

    def test_annualize_monthly_vs_arithmetic(self):
        """Compounded annual alpha > 12*monthly for positive alpha."""
        monthly_alpha = 0.005  # 0.5% per month
        ann_compound = annualize_monthly_alpha(monthly_alpha)
        ann_arith = 12 * monthly_alpha
        assert ann_compound > ann_arith - 1e-10

    def test_annualize_negative_alpha(self):
        """Negative monthly alpha → smaller (more negative) annualized alpha."""
        monthly_alpha = -0.001  # -0.1% per month
        ann = annualize_monthly_alpha(monthly_alpha)
        expected = (1 + monthly_alpha) ** 12 - 1
        assert abs(ann - expected) < 1e-10
        assert ann < 0


# ============================================================
# Factor construction tests
# ============================================================

class TestFactorConstruction:
    def test_smb_proxy_returns_series(self):
        """SMB proxy should be a named pandas Series."""
        T = 120
        dates = pd.date_range("1999-01-31", periods=T, freq="ME")
        small_cap = pd.Series(np.random.normal(0.007, 0.05, T), index=dates)
        large_cap = pd.Series(np.random.normal(0.005, 0.04, T), index=dates)
        smb = construct_smb_proxy(small_cap, large_cap)
        assert isinstance(smb, pd.Series)
        assert len(smb) == T

    def test_smb_proxy_formula(self):
        """SMB = small_cap - large_cap."""
        T = 60
        dates = pd.date_range("1999-01-31", periods=T, freq="ME")
        small = pd.Series(np.ones(T) * 0.01, index=dates)
        large = pd.Series(np.ones(T) * 0.005, index=dates)
        smb = construct_smb_proxy(small, large)
        assert np.allclose(smb.values, 0.005), "SMB should be 0.01 - 0.005 = 0.005"

    def test_hml_proxy_formula(self):
        """HML = value - growth."""
        T = 60
        dates = pd.date_range("1999-01-31", periods=T, freq="ME")
        value = pd.Series(np.ones(T) * 0.008, index=dates)
        growth = pd.Series(np.ones(T) * 0.006, index=dates)
        hml = construct_hml_proxy(value, growth)
        assert np.allclose(hml.values, 0.002), "HML should be 0.008 - 0.006 = 0.002"

    def test_align_monthly_series_intersection(self):
        """align_monthly_series returns intersection of dates."""
        T = 120
        dates_all = pd.date_range("1999-01-31", periods=T, freq="ME")
        dates_short = dates_all[12:]  # Skip first year
        s1 = pd.Series(np.ones(T), index=dates_all)
        s2 = pd.Series(np.ones(len(dates_short)), index=dates_short)
        aligned_s1, aligned_s2 = align_monthly_series(s1, s2)
        assert len(aligned_s1) == len(aligned_s2) == len(dates_short)


# ============================================================
# Summary table tests
# ============================================================

class TestSummaryTable:
    def test_summary_table_shape(self, synthetic_monthly_data):
        """Summary table should have one row per portfolio, expected columns."""
        d = synthetic_monthly_data
        portfolios = {
            "PORT": d["portfolio_excess"],
        }
        table = make_summary_table(portfolios, d["factors"])
        assert "PORT" in table.index
        assert "alpha_monthly" in table.columns
        assert "alpha_annualized" in table.columns
        assert "R_squared" in table.columns
        assert "beta_MKT" in table.columns
        assert "beta_SMB" in table.columns
        assert "beta_HML" in table.columns

    def test_summary_table_multiple_strategies(self, synthetic_monthly_data):
        """Table can handle multiple strategies."""
        d = synthetic_monthly_data
        factors = d["factors"]
        mkt = factors["MKT"]
        smb = factors["SMB"]

        port_a = 0.001 + 0.8 * mkt + 0.1 * smb + pd.Series(
            np.random.normal(0, 0.01, len(mkt)), index=mkt.index
        )
        port_b = 0.003 + 0.5 * mkt + 0.3 * smb + pd.Series(
            np.random.normal(0, 0.01, len(mkt)), index=mkt.index
        )
        portfolios = {"A": port_a, "B": port_b}
        table = make_summary_table(portfolios, factors)
        assert len(table) == 2
        assert "A" in table.index
        assert "B" in table.index

    def test_r_squared_in_table_range(self, synthetic_monthly_data):
        """R² values in summary table should be in [0, 1]."""
        d = synthetic_monthly_data
        portfolios = {"PORT": d["portfolio_excess"]}
        table = make_summary_table(portfolios, d["factors"])
        r2 = float(table.loc["PORT", "R_squared"])
        assert 0 <= r2 <= 1.0


# ============================================================
# Qualitative expectations tests
# ============================================================

class TestQualitativeExpectations:
    def test_ew_high_mkt_beta(self, synthetic_monthly_data):
        """
        A portfolio with near-total market exposure should have MKT beta close to 1.
        This simulates the paper's EW result (beta_MKT ~0.96).
        """
        d = synthetic_monthly_data
        mkt = d["factors"]["MKT"]
        # High-beta portfolio (like EW with full market correlation)
        eps = pd.Series(np.random.normal(0, 0.005, len(mkt)), index=mkt.index)
        ew_proxy = 0.96 * mkt + eps
        result = run_factor_regression(ew_proxy, d["factors"])
        assert result["betas"]["MKT"] > 0.75, f"EW-proxy beta_MKT={result['betas']['MKT']:.3f}"

    def test_high_alpha_portfolio_detected(self, synthetic_monthly_data):
        """Portfolio with persistent alpha should have significant positive alpha."""
        d = synthetic_monthly_data
        mkt = d["factors"]["MKT"]
        # MDP-like: lower beta but consistent alpha of ~2.26% annually ≈ 0.19% monthly
        alpha_monthly = 0.0019  # ~2.3% annual
        mdp_proxy = alpha_monthly + 0.57 * mkt + pd.Series(
            np.random.normal(0, 0.015, len(mkt)), index=mkt.index
        )
        result = run_factor_regression(mdp_proxy, d["factors"])
        # Alpha should be positive
        assert result["alpha"] > 0, f"High-alpha portfolio: alpha={result['alpha']:.4f}"

    def test_regression_positive_smb_for_non_cap(self, synthetic_monthly_data):
        """Non-cap-weighted strategies should exhibit positive SMB tilt."""
        d = synthetic_monthly_data
        mkt = d["factors"]["MKT"]
        smb = d["factors"]["SMB"]
        # ERC/MDP-like: positive SMB exposure
        non_cap = 0.001 + 0.7 * mkt + 0.35 * smb + pd.Series(
            np.random.normal(0, 0.01, len(mkt)), index=mkt.index
        )
        result = run_factor_regression(non_cap, d["factors"])
        # SMB beta should be positive
        assert result["betas"]["SMB"] > 0, f"SMB beta={result['betas']['SMB']:.3f}"
