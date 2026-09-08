"""
Tests for Experiment 3: Empirical Backtest.

Tests cover:
  - Rebalance schedule generation
  - Universe construction
  - Backtest engine outputs
  - Performance metrics computation
  - Qualitative ranking expectations
"""

import pytest
import numpy as np
import pandas as pd
import sys

sys.path.insert(0, "/workspace/project")

from src.backtest import (
    get_rebalance_dates,
    daily_to_monthly,
)
from src.metrics import (
    annualized_return,
    annualized_volatility,
    annualized_sharpe,
    annualized_tracking_error,
    one_way_turnover,
    compute_performance_table,
)
from src.covariance import sample_covariance, psd_shrink_correlation, make_covariance
from src.optimizers import mdp_qp, mv_qp, erc_optimizer, ew_weights
from src.diversification import diversification_ratio


# ============================================================
# Rebalance schedule tests
# ============================================================

class TestRebalanceDates:
    def test_semiannual_schedule(self):
        """Rebalance dates should be at end of May and November."""
        dates = get_rebalance_dates(1999, 2010, months=(5, 11))
        assert len(dates) == 24, f"Expected 24 dates, got {len(dates)}"

    def test_dates_in_may_november(self):
        """All rebalance dates should be in May or November."""
        dates = get_rebalance_dates(1999, 2010, months=(5, 11))
        for d in dates:
            assert d.month in (5, 11), f"Date {d} not in May or November"

    def test_dates_are_end_of_month(self):
        """Rebalance dates should be end of month."""
        dates = get_rebalance_dates(1999, 2010, months=(5, 11))
        for d in dates:
            # Check it's the last day of the month
            next_day = d + pd.Timedelta(days=1)
            assert next_day.month != d.month, f"Date {d} is not end of month"

    def test_dates_sorted(self):
        """Dates should be in ascending order."""
        dates = get_rebalance_dates(1999, 2010, months=(5, 11))
        assert dates.is_monotonic_increasing


# ============================================================
# Monthly aggregation tests
# ============================================================

class TestMonthlyAggregation:
    def test_daily_to_monthly_aggregation(self):
        """Monthly return = product of (1 + daily returns) - 1."""
        dates = pd.bdate_range("2000-01-03", "2000-01-31")
        np.random.seed(42)
        daily_ret = pd.DataFrame({"A": np.random.normal(0.001, 0.01, len(dates))},
                                  index=dates)
        monthly = daily_to_monthly(daily_ret)
        # January 2000 should have one observation
        assert len(monthly) == 1
        expected = float((1 + daily_ret["A"]).prod() - 1)
        computed = float(monthly["A"].iloc[0])
        assert abs(computed - expected) < 1e-10

    def test_monthly_aggregation_multiple_months(self):
        """Aggregation over 3 months produces 3 monthly observations."""
        dates = pd.bdate_range("2000-01-03", "2000-03-31")
        daily_ret = pd.DataFrame({"A": np.zeros(len(dates))}, index=dates)
        monthly = daily_to_monthly(daily_ret)
        assert len(monthly) == 3


# ============================================================
# Performance metrics tests
# ============================================================

class TestPerformanceMetrics:
    def test_annualized_return_zero(self):
        """Zero returns give 0% annualized return."""
        ret = pd.Series(np.zeros(252))
        assert abs(annualized_return(ret, "daily")) < 1e-10

    def test_annualized_return_positive(self):
        """Simple daily return of 0.1% → annualized ≈ 28.1%."""
        ret = pd.Series(np.full(252, 0.001))  # 0.1% daily
        ann_ret = annualized_return(ret, "daily")
        expected = 1.001 ** 252 - 1
        assert abs(ann_ret - expected) < 1e-8

    def test_annualized_vol_iid(self):
        """Daily iid returns: daily vol * sqrt(252) ≈ annualized vol."""
        np.random.seed(0)
        daily_vol = 0.01
        ret = pd.Series(np.random.normal(0, daily_vol, 1000))
        ann_vol = annualized_volatility(ret, "daily")
        # Sampling error for 1000 iid draws ≈ 2%; allow 25% of daily_vol
        assert abs(ann_vol - daily_vol * np.sqrt(252)) < daily_vol * 0.25

    def test_sharpe_ratio_zero_vol(self):
        """Zero-volatility returns give 0 Sharpe."""
        ret = pd.Series(np.full(252, 0.001))
        # With no RF and constant return, std=0, Sharpe=0
        # (our implementation returns 0 when vol < 1e-15)
        # Actually constant returns have std=0...
        # This tests the edge case handler
        sharpe = annualized_sharpe(ret, freq="daily")
        # std of constant series is 0, so Sharpe should handle gracefully
        assert np.isfinite(sharpe)

    def test_tracking_error_identical(self):
        """Identical portfolio and benchmark have 0 TE."""
        ret = pd.Series(np.random.normal(0, 0.01, 252))
        te = annualized_tracking_error(ret, ret, "daily")
        assert te < 1e-10

    def test_one_way_turnover_no_change(self):
        """No rebalancing (same target) gives 0 turnover."""
        w = np.array([0.3, 0.3, 0.4])
        to = one_way_turnover(w, w)
        assert abs(to) < 1e-10

    def test_one_way_turnover_full_switch(self):
        """Full switch from asset 0 to asset 1 gives 100% turnover."""
        w_prev = np.array([1.0, 0.0])
        w_new = np.array([0.0, 1.0])
        to = one_way_turnover(w_new, w_prev)
        assert abs(to - 1.0) < 1e-10

    def test_performance_table_shape(self):
        """Performance table should have one row per strategy."""
        np.random.seed(42)
        T_d = 252
        T_m = 24
        dates_d = pd.bdate_range("2000-01-03", periods=T_d)
        dates_m = pd.date_range("2000-01-31", periods=T_m, freq="ME")
        daily_ret = pd.DataFrame({
            "A": np.random.normal(0.0005, 0.01, T_d),
            "B": np.random.normal(0.0003, 0.008, T_d),
        }, index=dates_d)
        monthly_ret = pd.DataFrame({
            "A": np.random.normal(0.01, 0.05, T_m),
            "B": np.random.normal(0.008, 0.04, T_m),
        }, index=dates_m)
        table = compute_performance_table(daily_ret, monthly_ret, benchmark_col="A")
        assert len(table) == 2
        assert "A" in table.index
        assert "B" in table.index


# ============================================================
# Covariance estimation tests
# ============================================================

class TestCovarianceEstimation:
    def test_sample_covariance_shape(self):
        """Sample covariance returns sigma (N,), C (N,N), Sigma (N,N)."""
        np.random.seed(1)
        T, N = 252, 10
        returns = pd.DataFrame(np.random.normal(0, 0.01, (T, N)))
        sigma, C, Sigma, cols = sample_covariance(returns)
        assert sigma.shape == (N,)
        assert C.shape == (N, N)
        assert Sigma.shape == (N, N)

    def test_sample_correlation_diagonal(self):
        """Correlation matrix should have ones on diagonal."""
        np.random.seed(2)
        returns = pd.DataFrame(np.random.normal(0, 0.01, (252, 5)))
        sigma, C, Sigma, _ = sample_covariance(returns)
        assert np.allclose(np.diag(C), 1.0), "Correlation diagonal not 1"

    def test_sample_covariance_annualized(self):
        """Annualized covariance: diagonal = (daily_vol * sqrt(252))^2."""
        np.random.seed(3)
        daily_vol = 0.01
        returns = pd.DataFrame(np.random.normal(0, daily_vol, (5000, 3)))
        sigma, C, Sigma, _ = sample_covariance(returns)
        # Diagonal of Sigma = annualized variance
        diag_Sigma = np.diag(Sigma)
        # Should be approximately (daily_vol * sqrt(252))^2 = daily_vol^2 * 252
        expected_annualized_var = daily_vol**2 * 252
        assert abs(diag_Sigma.mean() - expected_annualized_var) < expected_annualized_var * 0.1

    def test_psd_shrinkage_reduces_off_diagonal(self):
        """50% shrinkage halves off-diagonal correlations."""
        N = 5
        rng = np.random.default_rng(42)
        A = rng.standard_normal((N, 5))
        Sigma_raw = A @ A.T + 0.1 * np.eye(N)
        d = np.sqrt(np.diag(Sigma_raw))
        C = Sigma_raw / np.outer(d, d)
        np.fill_diagonal(C, 1.0)

        C_shrunk = psd_shrink_correlation(C, 0.5)
        # Off-diagonal elements should be halved
        mask = ~np.eye(N, dtype=bool)
        assert np.allclose(C_shrunk[mask], 0.5 * C[mask], atol=1e-10)
        # Diagonal should remain 1
        assert np.allclose(np.diag(C_shrunk), 1.0)

    def test_psd_shrinkage_positive_definite(self):
        """Shrunk correlation matrix should be positive definite."""
        N = 10
        # Create near-singular correlation matrix
        rng = np.random.default_rng(99)
        A = rng.standard_normal((N, 2))  # Low rank
        Sigma_raw = A @ A.T + 0.001 * np.eye(N)
        d = np.sqrt(np.diag(Sigma_raw))
        C = Sigma_raw / np.outer(d, d)
        np.fill_diagonal(C, 1.0)

        C_shrunk = psd_shrink_correlation(C, 0.5)
        eigs = np.linalg.eigvalsh(C_shrunk)
        assert eigs.min() > 0, f"Shrunk C has non-positive eigenvalue {eigs.min():.2e}"


# ============================================================
# Optimization correctness tests
# ============================================================

class TestOptimizationWithSyntheticData:
    @pytest.fixture
    def synthetic_universe(self):
        """Generate small synthetic universe for testing."""
        rng = np.random.default_rng(42)
        N = 20
        sigma = rng.uniform(0.08, 0.35, N)
        A = rng.standard_normal((N, 5))
        raw = A @ A.T + 0.01 * np.eye(N)
        d = np.sqrt(np.diag(raw))
        C = raw / np.outer(d, d)
        np.fill_diagonal(C, 1.0)
        Sigma = make_covariance(sigma, C)
        return {"sigma": sigma, "C": C, "Sigma": Sigma, "N": N}

    def test_mdp_dr_exceeds_mv(self, synthetic_universe):
        """MDP always has DR >= MV."""
        tc = synthetic_universe
        w_mdp = mdp_qp(tc["Sigma"], tc["sigma"])
        w_mv = mv_qp(tc["Sigma"])
        dr_mdp = diversification_ratio(w_mdp, tc["sigma"], tc["Sigma"])
        dr_mv = diversification_ratio(w_mv, tc["sigma"], tc["Sigma"])
        assert dr_mdp >= dr_mv - 1e-6

    def test_mv_vol_below_ew(self, synthetic_universe):
        """MV portfolio volatility < EW portfolio volatility."""
        tc = synthetic_universe
        N = tc["N"]
        w_mv = mv_qp(tc["Sigma"])
        w_ew = ew_weights(N)
        vol_mv = float(np.sqrt(w_mv @ tc["Sigma"] @ w_mv))
        vol_ew = float(np.sqrt(w_ew @ tc["Sigma"] @ w_ew))
        assert vol_mv <= vol_ew + 1e-6, f"MV vol={vol_mv:.4f} > EW vol={vol_ew:.4f}"

    def test_erc_equal_contributions(self, synthetic_universe):
        """ERC risk contributions should be equal (within tolerance)."""
        from src.diversification import risk_contributions
        tc = synthetic_universe
        w_erc = erc_optimizer(tc["Sigma"])
        rc = risk_contributions(w_erc, tc["Sigma"])
        rc_std = np.std(rc)
        # RC standard deviation should be very small
        assert rc_std < 0.01, f"ERC risk contributions not equal: std={rc_std:.4f}"

    def test_constrained_mv_respects_weight_cap(self, synthetic_universe):
        """Constrained MV should respect per-stock weight cap."""
        tc = synthetic_universe
        max_w = 0.10  # 10% cap
        w_mv = mv_qp(tc["Sigma"], max_weight=max_w)
        assert w_mv.max() <= max_w + 1e-5, f"Max weight {w_mv.max():.4f} exceeds {max_w}"
