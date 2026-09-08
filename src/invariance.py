"""
Invariance testing for EW, ERC, MV, and MDP portfolios.

Tests: duplication invariance, leverage invariance, Polico invariance.

Custom implementation — Context7 found no library equivalent for these
exact invariance mapping computations (paper synthetic examples).
"""

import numpy as np
import pandas as pd
from typing import Optional
from src.covariance import make_covariance
from src.optimizers import ew_weights, mv_qp, mdp_qp, erc_optimizer
from src.diversification import risk_contributions, diversification_ratio


# ---------------------------------------------------------------------------
# Base universe solver
# ---------------------------------------------------------------------------

def solve_all_portfolios(
    sigma: np.ndarray,
    C: np.ndarray,
    names: list,
) -> dict:
    """
    Solve EW, ERC, MV, MDP for a given universe defined by (sigma, C).

    Parameters
    ----------
    sigma : (N,) asset volatilities.
    C     : (N, N) correlation matrix.
    names : List of asset names.

    Returns
    -------
    dict of {method: {'weights': array, 'rc': array, 'dr': float}}.
    """
    Sigma = make_covariance(sigma, C)
    N = len(sigma)
    result = {}

    # EW
    w_ew = ew_weights(N)
    result["EW"] = _portfolio_stats(w_ew, sigma, Sigma, names)

    # ERC
    w_erc = erc_optimizer(Sigma)
    result["ERC"] = _portfolio_stats(w_erc, sigma, Sigma, names)

    # MV
    try:
        w_mv = mv_qp(Sigma)
    except RuntimeError:
        w_mv = ew_weights(N)
    result["MV"] = _portfolio_stats(w_mv, sigma, Sigma, names)

    # MDP
    try:
        w_mdp = mdp_qp(Sigma, sigma)
    except RuntimeError:
        w_mdp = ew_weights(N)
    result["MDP"] = _portfolio_stats(w_mdp, sigma, Sigma, names)

    return result


def _portfolio_stats(
    w: np.ndarray,
    sigma: np.ndarray,
    Sigma: np.ndarray,
    names: list,
) -> dict:
    """Compute portfolio statistics for a given weight vector."""
    rc = risk_contributions(w, Sigma)
    dr = diversification_ratio(w, sigma, Sigma)
    return {
        "weights": pd.Series(w, index=names),
        "rc": pd.Series(rc, index=names),
        "dr": dr,
    }


# ---------------------------------------------------------------------------
# Duplication invariance
# ---------------------------------------------------------------------------

def build_duplication_universe(sigma_A: float, sigma_B: float, rho_AB: float) -> dict:
    """
    Build the {A1, A2, B} universe where A1 and A2 are identical copies of A.

    Correlation structure: corr(A1,A2)=1, corr(A1,B)=corr(A2,B)=rho_AB.
    Note: this matrix is singular (rank 2 for 3 assets).

    Parameters
    ----------
    sigma_A : Volatility of asset A.
    sigma_B : Volatility of asset B.
    rho_AB  : Correlation between A and B.

    Returns
    -------
    dict with sigma, C, Sigma, names.
    """
    sigma = np.array([sigma_A, sigma_A, sigma_B])
    names = ["A1", "A2", "B"]
    C = np.array([
        [1.0, 1.0, rho_AB],
        [1.0, 1.0, rho_AB],
        [rho_AB, rho_AB, 1.0],
    ])
    Sigma = make_covariance(sigma, C)
    return {"sigma": sigma, "C": C, "Sigma": Sigma, "names": names}


def map_duplication_exposures(weights: pd.Series) -> dict:
    """
    Map {A1, A2, B} holdings back to original {A, B} exposures.

    Exposure to original A = w_A1 + w_A2 (they are identical assets).
    Exposure to original B = w_B.

    Parameters
    ----------
    weights : Series with index ['A1', 'A2', 'B'].

    Returns
    -------
    dict {'A': float, 'B': float}.
    """
    return {
        "A": float(weights.get("A1", 0) + weights.get("A2", 0)),
        "B": float(weights.get("B", 0)),
    }


# ---------------------------------------------------------------------------
# Leverage invariance
# ---------------------------------------------------------------------------

def build_leverage_universe(sigma_A: float, sigma_B: float, rho_AB: float, leverage: float = 0.25) -> dict:
    """
    Build the {LA, B} universe where LA = leverage * A + (1-leverage) * cash.

    Parameters
    ----------
    sigma_A   : Volatility of original asset A.
    sigma_B   : Volatility of asset B.
    rho_AB    : Correlation between A and B.
    leverage  : Fraction of A in LA (e.g. 0.25 means LA = 0.25*A + 0.75*cash).

    Returns
    -------
    dict with sigma, C, Sigma, names, leverage_factor.
    """
    sigma_LA = leverage * sigma_A
    # corr(LA, B) = corr(leverage*A + (1-leverage)*cash, B) = leverage * corr(A,B) / corr(LA level)
    # Actually since cash has 0 correlation and volatility:
    # cov(LA, B) = leverage * cov(A, B) = leverage * rho_AB * sigma_A * sigma_B
    # vol(LA) = leverage * sigma_A
    # corr(LA, B) = cov(LA,B) / (vol(LA)*vol(B)) = (leverage * rho_AB * sigma_A * sigma_B)/(leverage*sigma_A*sigma_B)
    # = rho_AB (same correlation!)
    rho_LA_B = rho_AB

    sigma = np.array([sigma_LA, sigma_B])
    names = ["LA", "B"]
    C = np.array([
        [1.0, rho_LA_B],
        [rho_LA_B, 1.0],
    ])
    Sigma = make_covariance(sigma, C)
    return {
        "sigma": sigma,
        "C": C,
        "Sigma": Sigma,
        "names": names,
        "leverage_factor": leverage,
    }


def map_leverage_exposures(weights: pd.Series, leverage: float = 0.25) -> dict:
    """
    Map {LA, B} holdings back to original {A, cash, B} exposures.

    LA = leverage * A + (1-leverage) * cash
    => w_LA units of LA = leverage * w_LA exposure to A, (1-leverage)*w_LA exposure to cash.

    Parameters
    ----------
    weights  : Series with index ['LA', 'B'].
    leverage : Fraction of A in LA (default 0.25 per paper).

    Returns
    -------
    dict {'A': float, 'B': float, 'cash': float}.
    """
    w_LA = float(weights.get("LA", 0))
    w_B = float(weights.get("B", 0))
    return {
        "A": leverage * w_LA,
        "B": w_B,
        "cash": (1 - leverage) * w_LA,
    }


# ---------------------------------------------------------------------------
# Polico invariance
# ---------------------------------------------------------------------------

def build_polico_universe(
    sigma_A: float,
    sigma_B: float,
    rho_AB: float,
    polico_weights: tuple = (0.5, 0.25, 0.25),
) -> dict:
    """
    Build the {A, B, Polico} universe where Polico is a linear combination.

    Polico = w_PA * A + w_PB * B + w_Pcash * cash.

    Derive sigma_Polico and correlations from the base {A,B} model.

    Parameters
    ----------
    sigma_A        : Volatility of A.
    sigma_B        : Volatility of B.
    rho_AB         : Correlation between A and B.
    polico_weights : (w_PA, w_PB, w_Pcash) weights defining Polico.

    Returns
    -------
    dict with sigma, C, Sigma, names, polico_composition.
    """
    w_PA, w_PB, w_Pcash = polico_weights
    # Variance of Polico:
    # Var(Polico) = w_PA^2 sigma_A^2 + w_PB^2 sigma_B^2
    #              + 2 w_PA w_PB rho_AB sigma_A sigma_B
    var_P = (
        w_PA ** 2 * sigma_A ** 2
        + w_PB ** 2 * sigma_B ** 2
        + 2 * w_PA * w_PB * rho_AB * sigma_A * sigma_B
    )
    sigma_P = np.sqrt(var_P)

    # Correlation of A and Polico:
    # cov(A, P) = w_PA sigma_A^2 + w_PB rho_AB sigma_A sigma_B
    cov_AP = w_PA * sigma_A ** 2 + w_PB * rho_AB * sigma_A * sigma_B
    rho_AP = cov_AP / (sigma_A * sigma_P)

    # Correlation of B and Polico:
    # cov(B, P) = w_PA rho_AB sigma_A sigma_B + w_PB sigma_B^2
    cov_BP = w_PA * rho_AB * sigma_A * sigma_B + w_PB * sigma_B ** 2
    rho_BP = cov_BP / (sigma_B * sigma_P)

    sigma = np.array([sigma_A, sigma_B, sigma_P])
    names = ["A", "B", "Polico"]
    C = np.array([
        [1.0, rho_AB, rho_AP],
        [rho_AB, 1.0, rho_BP],
        [rho_AP, rho_BP, 1.0],
    ])
    Sigma = make_covariance(sigma, C)
    return {
        "sigma": sigma,
        "C": C,
        "Sigma": Sigma,
        "names": names,
        "sigma_P": sigma_P,
        "rho_AP": rho_AP,
        "rho_BP": rho_BP,
        "polico_composition": {"A": w_PA, "B": w_PB, "cash": w_Pcash},
    }


def map_polico_exposures(weights: pd.Series, polico_comp: dict) -> dict:
    """
    Map {A, B, Polico} holdings back to original {A, B, cash} exposures.

    Polico = polico_comp['A'] * A + polico_comp['B'] * B + polico_comp['cash'] * cash.

    Parameters
    ----------
    weights     : Series with index ['A', 'B', 'Polico'].
    polico_comp : Dict with keys 'A', 'B', 'cash' giving Polico decomposition.

    Returns
    -------
    dict {'A': float, 'B': float, 'cash': float}.
    """
    w_A = float(weights.get("A", 0))
    w_B = float(weights.get("B", 0))
    w_P = float(weights.get("Polico", 0))
    return {
        "A": w_A + polico_comp["A"] * w_P,
        "B": w_B + polico_comp["B"] * w_P,
        "cash": polico_comp["cash"] * w_P,
    }


# ---------------------------------------------------------------------------
# Invariance compliance check
# ---------------------------------------------------------------------------

def check_invariance(
    original_exposure: dict,
    transformed_exposure: dict,
    tol: float = 0.02,
) -> bool:
    """
    Check whether mapped original exposures match base-universe exposures.

    Parameters
    ----------
    original_exposure    : Dict {'A': float, 'B': float} from base universe.
    transformed_exposure : Dict {'A': float, 'B': float} after mapping.
    tol                  : Tolerance for equality (default 2% for paper rounding).

    Returns
    -------
    bool True if invariant (exposures match within tol).
    """
    for key in ["A", "B"]:
        if abs(original_exposure.get(key, 0) - transformed_exposure.get(key, 0)) > tol:
            return False
    return True


def build_invariance_table(
    base_portfolios: dict,
    test_portfolios: dict,
    exposure_map_fn,
    map_kwargs: dict = None,
    tol: float = 0.02,
    normalize_risky: bool = False,
) -> pd.DataFrame:
    """
    Build invariance compliance table for a given transformation.

    Parameters
    ----------
    base_portfolios  : dict of {method: stats} from base {A,B} universe.
    test_portfolios  : dict of {method: stats} from transformed universe.
    exposure_map_fn  : Function mapping transformed weights -> original exposures.
    map_kwargs       : Extra kwargs for exposure_map_fn.
    tol              : Tolerance for invariance check.
    normalize_risky  : If True, normalise mapped A and B to sum to 1 (i.e.
                       compare risky-only proportions, stripping out cash).
                       Required for leverage invariance where cash is embedded
                       in the leveraged asset and the paper compares risky
                       proportions, not total capital allocations.

    Returns
    -------
    pd.DataFrame with rows per method.
    """
    map_kwargs = map_kwargs or {}
    rows = []
    methods = ["EW", "ERC", "MV", "MDP"]

    for method in methods:
        if method not in test_portfolios:
            continue
        test_stats = test_portfolios[method]
        transformed_weights = test_stats["weights"]
        mapped = exposure_map_fn(transformed_weights, **map_kwargs)

        # Optionally normalise risky exposures (strip cash, renorm A+B→1).
        if normalize_risky:
            risky_total = mapped.get("A", 0) + mapped.get("B", 0)
            if risky_total > 1e-12:
                mapped_cmp = {
                    "A": mapped.get("A", 0) / risky_total,
                    "B": mapped.get("B", 0) / risky_total,
                }
            else:
                mapped_cmp = {"A": 0.0, "B": 0.0}
        else:
            mapped_cmp = mapped

        base_stats = base_portfolios.get(method, {})
        base_w = base_stats.get("weights", pd.Series(dtype=float))
        base_exp = {"A": float(base_w.get("A", 0)), "B": float(base_w.get("B", 0))}

        invariant = check_invariance(base_exp, mapped_cmp, tol=tol)

        row = {
            "Method": method,
            "Transformed Weights": ", ".join(
                f"{k}={v:.1%}" for k, v in transformed_weights.items()
            ),
            "RC": ", ".join(
                f"{k}={v:.1%}" for k, v in test_stats["rc"].items()
            ),
            "Mapped A%": f"{mapped_cmp.get('A', 0):.1%}",
            "Mapped B%": f"{mapped_cmp.get('B', 0):.1%}",
        }
        if "cash" in mapped and not normalize_risky:
            row["Mapped Cash%"] = f"{mapped.get('cash', 0):.1%}"
        row["Base A%"] = f"{base_exp['A']:.1%}"
        row["Base B%"] = f"{base_exp['B']:.1%}"
        row["Invariant"] = "✓" if invariant else "✗"
        rows.append(row)

    return pd.DataFrame(rows).set_index("Method")
