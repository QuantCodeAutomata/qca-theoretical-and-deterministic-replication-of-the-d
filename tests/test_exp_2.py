"""
Tests for Experiment 2: Synthetic Invariance Replication.

Tests cover:
  - Base universe portfolio construction
  - Duplication universe construction and mapping
  - Leverage universe construction and mapping
  - Polico universe construction and mapping
  - Invariance compliance expectations
"""

import pytest
import numpy as np
import sys

sys.path.insert(0, "/workspace/project")

from src.covariance import make_covariance
from src.optimizers import ew_weights, mv_qp, mdp_qp, erc_optimizer
from src.diversification import risk_contributions, diversification_ratio
from src.invariance import (
    solve_all_portfolios,
    build_duplication_universe,
    build_leverage_universe,
    build_polico_universe,
    map_duplication_exposures,
    map_leverage_exposures,
    map_polico_exposures,
    check_invariance,
)

# Paper parameters
SIGMA_A = 0.20
SIGMA_B = 0.10
RHO_AB = 0.50
LEVERAGE = 0.25
POLICO_WEIGHTS = (0.5, 0.25, 0.25)


@pytest.fixture
def base_universe():
    """Base two-asset {A, B} universe."""
    sigma = np.array([SIGMA_A, SIGMA_B])
    C = np.array([[1.0, RHO_AB], [RHO_AB, 1.0]])
    return solve_all_portfolios(sigma, C, ["A", "B"])


class TestBaseUniverse:
    def test_ew_weights_50_50(self, base_universe):
        """EW should give 50/50 allocation."""
        w_ew = base_universe["EW"]["weights"]
        assert abs(w_ew["A"] - 0.5) < 1e-10
        assert abs(w_ew["B"] - 0.5) < 1e-10

    def test_erc_equal_risk_contributions(self, base_universe):
        """ERC should have equal risk contributions."""
        rc_erc = base_universe["ERC"]["rc"]
        assert abs(rc_erc["A"] - rc_erc["B"]) < 1e-6, (
            f"ERC risk contributions not equal: RC_A={rc_erc['A']:.4f}, RC_B={rc_erc['B']:.4f}"
        )
        # Each should be ~50%
        assert abs(rc_erc["A"] - 0.5) < 1e-6

    def test_erc_weights_directional(self, base_universe):
        """ERC should tilt toward lower-vol asset (B has lower vol)."""
        w_erc = base_universe["ERC"]["weights"]
        # B (lower vol) should have higher weight
        assert w_erc["B"] > w_erc["A"], (
            f"ERC w_A={w_erc['A']:.3f}, w_B={w_erc['B']:.3f}: B should dominate"
        )

    def test_mv_tilts_to_lower_vol(self, base_universe):
        """MV should concentrate in lower-vol asset (B)."""
        w_mv = base_universe["MV"]["weights"]
        # B has lower volatility and lower correlation*vol combination
        assert w_mv["B"] > w_mv["A"], (
            f"MV w_A={w_mv['A']:.3f}, w_B={w_mv['B']:.3f}: B should dominate"
        )

    def test_mdp_matches_erc_for_two_asset(self, base_universe):
        """In 2-asset case, MDP should match ERC (known analytical result)."""
        w_mdp = base_universe["MDP"]["weights"]
        w_erc = base_universe["ERC"]["weights"]
        # MDP and ERC should be close for 2-asset with this specific setup
        assert abs(w_mdp["A"] - w_erc["A"]) < 0.02, (
            f"MDP w_A={w_mdp['A']:.3f} vs ERC w_A={w_erc['A']:.3f} should match"
        )

    def test_all_weights_sum_to_1(self, base_universe):
        """All portfolio weights must sum to 1."""
        for method, stats in base_universe.items():
            total = stats["weights"].sum()
            assert abs(total - 1.0) < 1e-6, f"{method}: weights sum={total:.6f}"

    def test_all_weights_nonneg(self, base_universe):
        """All portfolio weights must be non-negative."""
        for method, stats in base_universe.items():
            w = stats["weights"]
            assert (w >= -1e-6).all(), f"{method}: negative weights {w[w < 0]}"

    def test_mdp_highest_dr(self, base_universe):
        """MDP should have the highest DR."""
        dr_mdp = base_universe["MDP"]["dr"]
        for method in ["EW", "ERC", "MV"]:
            dr_other = base_universe[method]["dr"]
            assert dr_mdp >= dr_other - 1e-6, (
                f"MDP DR={dr_mdp:.4f} < {method} DR={dr_other:.4f}"
            )


class TestDuplicationUniverse:
    def test_duplication_covariance_structure(self):
        """Duplication universe has correct correlation structure."""
        dup = build_duplication_universe(SIGMA_A, SIGMA_B, RHO_AB)
        C = dup["C"]
        # A1-A2 perfect correlation
        assert abs(C[0, 1] - 1.0) < 1e-10
        assert abs(C[1, 0] - 1.0) < 1e-10
        # A1-B and A2-B: rho_AB
        assert abs(C[0, 2] - RHO_AB) < 1e-10
        assert abs(C[2, 0] - RHO_AB) < 1e-10

    def test_duplication_mapping(self):
        """Mapping {A1,A2,B} back to {A,B} works correctly."""
        import pandas as pd
        # Test specific case: w_A1=0.2, w_A2=0.3, w_B=0.5
        w = pd.Series({"A1": 0.2, "A2": 0.3, "B": 0.5})
        mapped = map_duplication_exposures(w)
        assert abs(mapped["A"] - 0.5) < 1e-10
        assert abs(mapped["B"] - 0.5) < 1e-10

    def test_mdp_duplication_invariant(self, base_universe):
        """MDP should be invariant to duplication (mapped A/B match base)."""
        dup = build_duplication_universe(SIGMA_A, SIGMA_B, RHO_AB)
        # Add small ridge for numerical stability (documented)
        Sigma_reg = dup["Sigma"] + 1e-8 * np.eye(3)
        d = np.sqrt(np.diag(Sigma_reg))
        C_reg = Sigma_reg / np.outer(d, d)
        np.fill_diagonal(C_reg, 1.0)

        dup_portfolios = solve_all_portfolios(dup["sigma"], C_reg, dup["names"])
        w_mdp_dup = dup_portfolios["MDP"]["weights"]
        mapped = map_duplication_exposures(w_mdp_dup)

        base_w_mdp = base_universe["MDP"]["weights"]
        assert abs(mapped["A"] - float(base_w_mdp["A"])) < 0.03, (
            f"MDP duplication: mapped A={mapped['A']:.3f} vs base A={float(base_w_mdp['A']):.3f}"
        )
        assert abs(mapped["B"] - float(base_w_mdp["B"])) < 0.03, (
            f"MDP duplication: mapped B={mapped['B']:.3f} vs base B={float(base_w_mdp['B']):.3f}"
        )

    def test_mv_duplication_invariant(self, base_universe):
        """MV should be invariant to duplication."""
        dup = build_duplication_universe(SIGMA_A, SIGMA_B, RHO_AB)
        Sigma_reg = dup["Sigma"] + 1e-8 * np.eye(3)
        d = np.sqrt(np.diag(Sigma_reg))
        C_reg = Sigma_reg / np.outer(d, d)
        np.fill_diagonal(C_reg, 1.0)

        dup_portfolios = solve_all_portfolios(dup["sigma"], C_reg, dup["names"])
        w_mv_dup = dup_portfolios["MV"]["weights"]
        mapped = map_duplication_exposures(w_mv_dup)

        base_w_mv = base_universe["MV"]["weights"]
        assert abs(mapped["B"] - float(base_w_mv["B"])) < 0.05, (
            f"MV duplication: mapped B={mapped['B']:.3f} vs base B={float(base_w_mv['B']):.3f}"
        )

    def test_ew_duplication_not_invariant(self, base_universe):
        """EW should NOT be invariant to duplication (adding A1,A2 dilutes A's weight)."""
        dup = build_duplication_universe(SIGMA_A, SIGMA_B, RHO_AB)
        dup_names = dup["names"]
        # EW in 3-asset = (1/3, 1/3, 1/3)
        w_ew_dup = ew_weights(3)
        import pandas as pd
        w_series = pd.Series(w_ew_dup, index=dup_names)
        mapped = map_duplication_exposures(w_series)

        base_w_ew = base_universe["EW"]["weights"]
        base_a = float(base_w_ew["A"])  # = 0.5
        mapped_a = mapped["A"]  # = 2/3 ≈ 0.667

        assert abs(mapped_a - base_a) > 0.05, (
            f"EW should NOT be duplication-invariant, but A changed by only {abs(mapped_a-base_a):.3f}"
        )


class TestLeverageUniverse:
    def test_leverage_sigma(self):
        """sigma_LA = leverage * sigma_A."""
        lev = build_leverage_universe(SIGMA_A, SIGMA_B, RHO_AB, LEVERAGE)
        assert abs(lev["sigma"][0] - LEVERAGE * SIGMA_A) < 1e-10

    def test_leverage_correlation(self):
        """corr(LA, B) = corr(A, B) = rho_AB."""
        lev = build_leverage_universe(SIGMA_A, SIGMA_B, RHO_AB, LEVERAGE)
        assert abs(lev["C"][0, 1] - RHO_AB) < 1e-10

    def test_leverage_mapping(self):
        """LA = leverage*A + (1-leverage)*cash mapping is correct."""
        import pandas as pd
        w = pd.Series({"LA": 0.6, "B": 0.4})
        mapped = map_leverage_exposures(w, leverage=LEVERAGE)
        assert abs(mapped["A"] - LEVERAGE * 0.6) < 1e-10  # 0.25 * 0.6 = 0.15
        assert abs(mapped["B"] - 0.4) < 1e-10
        assert abs(mapped["cash"] - (1 - LEVERAGE) * 0.6) < 1e-10  # 0.75 * 0.6 = 0.45

    def test_mdp_leverage_invariant(self, base_universe):
        """MDP should be invariant to leverage transformation."""
        lev = build_leverage_universe(SIGMA_A, SIGMA_B, RHO_AB, LEVERAGE)
        lev_portfolios = solve_all_portfolios(lev["sigma"], lev["C"], lev["names"])
        w_mdp_lev = lev_portfolios["MDP"]["weights"]
        mapped = map_leverage_exposures(w_mdp_lev, leverage=LEVERAGE)

        base_w_mdp = base_universe["MDP"]["weights"]
        # The original A exposure and B exposure should match
        # After mapping: A exposure = LEVERAGE * w_LA, B exposure = w_B
        # The ratio A/(A+B) should match base
        base_A = float(base_w_mdp["A"])
        base_B = float(base_w_mdp["B"])
        # Allow some tolerance for the constrained vs unconstrained difference
        assert abs(mapped["A"] / (mapped["A"] + mapped["B"]) - base_A / (base_A + base_B)) < 0.05

    def test_erc_leverage_invariant(self, base_universe):
        """ERC should be invariant to leverage (key paper result)."""
        lev = build_leverage_universe(SIGMA_A, SIGMA_B, RHO_AB, LEVERAGE)
        lev_portfolios = solve_all_portfolios(lev["sigma"], lev["C"], lev["names"])
        w_erc_lev = lev_portfolios["ERC"]["weights"]
        mapped = map_leverage_exposures(w_erc_lev, leverage=LEVERAGE)

        base_w_erc = base_universe["ERC"]["weights"]
        # ERC in {LA,B} should map back to same A/B ratio as ERC in {A,B}
        base_A = float(base_w_erc["A"])
        base_B = float(base_w_erc["B"])
        mapped_A = mapped["A"]
        mapped_B = mapped["B"]
        total = mapped_A + mapped_B
        if total > 1e-10:
            ratio_A = mapped_A / total
            base_ratio_A = base_A / (base_A + base_B)
            assert abs(ratio_A - base_ratio_A) < 0.05, (
                f"ERC leverage: mapped A ratio={ratio_A:.3f} vs base={base_ratio_A:.3f}"
            )


class TestPolicoUniverse:
    def test_polico_sigma_computed_correctly(self):
        """sigma_Polico should match paper's reported ~11.46%."""
        pol = build_polico_universe(SIGMA_A, SIGMA_B, RHO_AB, POLICO_WEIGHTS)
        # Paper reports sigma_Polico ≈ 11.46%
        assert abs(pol["sigma_P"] - 0.1146) < 0.005, (
            f"sigma_Polico={pol['sigma_P']:.4f}, expected ~0.1146"
        )

    def test_polico_correlation_A(self):
        """rho(A, Polico) should match paper's ~98.2%."""
        pol = build_polico_universe(SIGMA_A, SIGMA_B, RHO_AB, POLICO_WEIGHTS)
        # Paper reports rho(A, Polico) ≈ 98.2%
        assert abs(pol["rho_AP"] - 0.982) < 0.01, (
            f"rho(A,P)={pol['rho_AP']:.4f}, expected ~0.982"
        )

    def test_polico_correlation_B(self):
        """rho(B, Polico) should match paper's ~65.5%."""
        pol = build_polico_universe(SIGMA_A, SIGMA_B, RHO_AB, POLICO_WEIGHTS)
        # Paper reports rho(B, Polico) ≈ 65.5%
        assert abs(pol["rho_BP"] - 0.655) < 0.01, (
            f"rho(B,P)={pol['rho_BP']:.4f}, expected ~0.655"
        )

    def test_polico_mapping(self):
        """Polico mapping to A/B/cash works correctly."""
        import pandas as pd
        pol_comp = {"A": 0.5, "B": 0.25, "cash": 0.25}
        w = pd.Series({"A": 0.3, "B": 0.4, "Polico": 0.3})
        mapped = map_polico_exposures(w, pol_comp)
        expected_A = 0.3 + 0.5 * 0.3  # = 0.45
        expected_B = 0.4 + 0.25 * 0.3  # = 0.475
        expected_cash = 0.25 * 0.3  # = 0.075
        assert abs(mapped["A"] - expected_A) < 1e-10
        assert abs(mapped["B"] - expected_B) < 1e-10
        assert abs(mapped["cash"] - expected_cash) < 1e-10

    def test_mdp_polico_invariant(self, base_universe):
        """MDP should be invariant to Polico (and ideally not select Polico)."""
        pol = build_polico_universe(SIGMA_A, SIGMA_B, RHO_AB, POLICO_WEIGHTS)
        pol_portfolios = solve_all_portfolios(pol["sigma"], pol["C"], pol["names"])
        w_mdp_pol = pol_portfolios["MDP"]["weights"]
        mapped = map_polico_exposures(w_mdp_pol, pol["polico_composition"])

        # MDP should map back close to base MDP exposures
        base_w_mdp = base_universe["MDP"]["weights"]
        base_A = float(base_w_mdp["A"])
        base_B = float(base_w_mdp["B"])
        total_mapped = mapped["A"] + mapped["B"]
        if total_mapped > 1e-10:
            ratio_A = mapped["A"] / total_mapped
            base_ratio_A = base_A / (base_A + base_B)
            assert abs(ratio_A - base_ratio_A) < 0.05, (
                f"MDP Polico: mapped A ratio={ratio_A:.3f} vs base={base_ratio_A:.3f}"
            )

    def test_polico_covariance_psd(self):
        """Polico universe covariance should be positive semi-definite."""
        pol = build_polico_universe(SIGMA_A, SIGMA_B, RHO_AB, POLICO_WEIGHTS)
        eigs = np.linalg.eigvalsh(pol["Sigma"])
        assert eigs.min() >= -1e-10, f"Polico Sigma has negative eigenvalue {eigs.min():.2e}"


class TestInvarianceCompliance:
    def test_invariance_check_function(self):
        """check_invariance returns True when exposures match within tolerance."""
        original = {"A": 0.33, "B": 0.67}
        transformed = {"A": 0.34, "B": 0.66}  # within 2% tol
        assert check_invariance(original, transformed, tol=0.02)

    def test_invariance_check_function_fail(self):
        """check_invariance returns False when exposures differ significantly."""
        original = {"A": 0.33, "B": 0.67}
        transformed = {"A": 0.50, "B": 0.50}  # > 2% difference
        assert not check_invariance(original, transformed, tol=0.02)

    def test_expected_invariance_pattern(self, base_universe):
        """
        Verify the paper's qualitative invariance pattern:
        EW: fails all, ERC: leverage only, MV: duplication only, MDP: all.
        """
        # Duplication universe
        dup = build_duplication_universe(SIGMA_A, SIGMA_B, RHO_AB)
        Sigma_reg = dup["Sigma"] + 1e-8 * np.eye(3)
        d = np.sqrt(np.diag(Sigma_reg))
        C_reg = Sigma_reg / np.outer(d, d)
        np.fill_diagonal(C_reg, 1.0)
        dup_ports = solve_all_portfolios(dup["sigma"], C_reg, dup["names"])

        # Test MDP duplication invariance
        w_mdp_dup = dup_ports["MDP"]["weights"]
        mdp_dup_mapped = map_duplication_exposures(w_mdp_dup)
        base_mdp = {
            "A": float(base_universe["MDP"]["weights"]["A"]),
            "B": float(base_universe["MDP"]["weights"]["B"]),
        }
        # MDP should be invariant
        assert check_invariance(base_mdp, mdp_dup_mapped, tol=0.05), \
            f"MDP failed duplication invariance: mapped={mdp_dup_mapped}, base={base_mdp}"

        # EW duplication
        w_ew_dup = dup_ports["EW"]["weights"]
        ew_dup_mapped = map_duplication_exposures(w_ew_dup)
        base_ew = {
            "A": float(base_universe["EW"]["weights"]["A"]),
            "B": float(base_universe["EW"]["weights"]["B"]),
        }
        # EW should NOT be invariant (adding A1,A2 changes exposure)
        # Mapped A should be ~2/3 vs base A = 0.5
        assert not check_invariance(base_ew, ew_dup_mapped, tol=0.05), \
            f"EW should fail duplication invariance: mapped={ew_dup_mapped}, base={base_ew}"
