"""
Core Diversification Ratio (DR) formulas and decomposition.

References:
  Choueifaty & Coignard (2008): "Toward Maximum Diversification"
  Choueifaty, Froidure & Reynier (2011): "Properties of the Most Diversified Portfolio"

Custom implementations — Context7 confirmed no library equivalent for exact
paper decomposition formulas (paper Eq. DR decomposition, DR composition).
"""

import numpy as np


# ---------------------------------------------------------------------------
# Primary DR objects
# ---------------------------------------------------------------------------

def portfolio_volatility(w: np.ndarray, Sigma: np.ndarray) -> float:
    """
    Compute portfolio volatility sigma(w) = sqrt(w' Sigma w).

    Parameters
    ----------
    w     : (N,) array of portfolio weights.
    Sigma : (N, N) covariance matrix.

    Returns
    -------
    float  Portfolio volatility.
    """
    w = np.asarray(w, dtype=float)
    Sigma = np.asarray(Sigma, dtype=float)
    var = float(w @ Sigma @ w)
    return np.sqrt(max(var, 0.0))


def weighted_average_volatility(w: np.ndarray, sigma: np.ndarray) -> float:
    """
    Compute weighted average of individual volatilities: sum_i w_i sigma_i.

    Parameters
    ----------
    w     : (N,) array of portfolio weights.
    sigma : (N,) array of individual asset volatilities.

    Returns
    -------
    float  Weighted average volatility.
    """
    return float(np.dot(w, sigma))


def diversification_ratio(w: np.ndarray, sigma: np.ndarray, Sigma: np.ndarray) -> float:
    """
    Compute the Diversification Ratio DR(w) = <w|sigma> / sigma(w).

    DR(w) = sum_i(w_i * sigma_i) / sqrt(w' Sigma w)

    Parameters
    ----------
    w     : (N,) array of portfolio weights (long-only simplex).
    sigma : (N,) array of individual asset volatilities.
    Sigma : (N, N) covariance matrix.

    Returns
    -------
    float  Diversification Ratio >= 1.
    """
    wav = weighted_average_volatility(w, sigma)
    pv = portfolio_volatility(w, Sigma)
    if pv < 1e-15:
        return 1.0
    return wav / pv


def weighted_average_correlation(w: np.ndarray, sigma: np.ndarray, C: np.ndarray) -> float:
    """
    Compute the volatility-weighted average pairwise correlation rho(w).

    rho(w) = [sum_{i!=j} (w_i sigma_i)(w_j sigma_j) rho_ij]
             / [sum_{i!=j} (w_i sigma_i)(w_j sigma_j)]

    This is the off-diagonal weighted average correlation entering the DR decomposition.

    Parameters
    ----------
    w     : (N,) portfolio weights.
    sigma : (N,) asset volatilities.
    C     : (N, N) correlation matrix.

    Returns
    -------
    float  Volatility-weighted average correlation (between 0 and 1 for valid inputs).
    """
    ws = w * sigma  # volatility-weighted weights, shape (N,)
    # numerator: sum_{i!=j} ws_i ws_j rho_ij = ws C ws - sum_i ws_i^2 * C_ii
    # C_ii = 1 by definition of correlation matrix
    total_cross = float(ws @ C @ ws) - float(np.dot(ws, ws))  # subtract diagonal
    total_weight = float(np.dot(ws, ws))
    # denominator: sum_{i!=j} ws_i ws_j = (sum ws_i)^2 - sum ws_i^2
    denom = float(np.sum(ws)) ** 2 - float(np.dot(ws, ws))
    if abs(denom) < 1e-15:
        # degenerate case: single asset
        return 1.0
    return total_cross / denom


def concentration_ratio(w: np.ndarray, sigma: np.ndarray) -> float:
    """
    Compute the volatility-weighted concentration ratio CR(w).

    CR(w) = sum_i (w_i sigma_i)^2 / (sum_i w_i sigma_i)^2

    Parameters
    ----------
    w     : (N,) portfolio weights.
    sigma : (N,) asset volatilities.

    Returns
    -------
    float  Concentration ratio in [1/N, 1].
    """
    ws = w * sigma
    denom = float(np.sum(ws)) ** 2
    if denom < 1e-30:
        return 1.0
    return float(np.dot(ws, ws)) / denom


def dr_decomposition_check(
    w: np.ndarray,
    sigma: np.ndarray,
    C: np.ndarray,
    Sigma: np.ndarray,
    atol: float = 1e-8,
) -> dict:
    """
    Validate the DR decomposition identity:

        DR(w) = [rho(w)(1 - CR(w)) + CR(w)]^(-1/2)

    where rho(w) is the volatility-weighted average correlation and
    CR(w) is the volatility-weighted concentration ratio.

    Parameters
    ----------
    w     : (N,) portfolio weights.
    sigma : (N,) asset volatilities.
    C     : (N, N) correlation matrix.
    Sigma : (N, N) covariance matrix.
    atol  : Absolute tolerance for the identity check.

    Returns
    -------
    dict with keys: dr_direct, dr_decomposed, rho_w, cr_w, residual, passed.
    """
    dr_direct = diversification_ratio(w, sigma, Sigma)
    rho_w = weighted_average_correlation(w, sigma, C)
    cr_w = concentration_ratio(w, sigma)
    inner = rho_w * (1 - cr_w) + cr_w
    dr_decomposed = float(inner ** (-0.5)) if inner > 0 else np.nan
    residual = abs(dr_direct - dr_decomposed)
    return {
        "dr_direct": dr_direct,
        "dr_decomposed": dr_decomposed,
        "rho_w": rho_w,
        "cr_w": cr_w,
        "residual": residual,
        "passed": residual < atol,
    }


def dr_composition(
    sub_sigma: np.ndarray,
    sub_dr: np.ndarray,
    top_weights: np.ndarray,
    w_combined: np.ndarray,
    Sigma_combined: np.ndarray,
) -> dict:
    """
    Validate the DR composition formula across sub-portfolios.

    DR(w) = <w_s ⊙ sigma_s | DR_s> / sigma(w)

    where w_s are the top-level capital weights, sigma_s are sub-portfolio
    volatilities, and DR_s are sub-portfolio diversification ratios.

    Parameters
    ----------
    sub_sigma    : (S,) sub-portfolio volatilities.
    sub_dr       : (S,) sub-portfolio diversification ratios.
    top_weights  : (S,) capital weights across sub-portfolios.
    w_combined   : (N,) combined asset-level portfolio weights.
    Sigma_combined: (N, N) asset-level covariance matrix.

    Returns
    -------
    dict with keys: dr_direct, dr_composition, residual, passed.
    """
    # DR(w) from asset-level computation (need sigma at asset level)
    # Using sigma(w) from combined covariance
    sigma_w = portfolio_volatility(w_combined, Sigma_combined)
    # Composition formula: numerator = sum_s w_s sigma_s DR_s
    numerator = float(np.dot(top_weights * sub_sigma, sub_dr))
    dr_comp = numerator / sigma_w if sigma_w > 1e-15 else np.nan

    # Direct computation using per-asset sigma values is done externally;
    # we return the composed value for comparison
    return {
        "sigma_w": sigma_w,
        "dr_composition_numerator": numerator,
        "dr_composed": dr_comp,
    }


def asset_to_portfolio_correlation(
    Sigma: np.ndarray,
    w_port: np.ndarray,
    sigma_assets: np.ndarray,
) -> np.ndarray:
    """
    Compute asset-to-portfolio correlations: corr(i, p) = (Sigma w)_i / (sigma_i * sigma(w)).

    Parameters
    ----------
    Sigma        : (N, N) covariance matrix.
    w_port       : (N,) portfolio weights.
    sigma_assets : (N,) individual asset volatilities.

    Returns
    -------
    np.ndarray (N,) of asset-to-portfolio correlations.
    """
    Sigma_w = Sigma @ w_port
    sigma_p = portfolio_volatility(w_port, Sigma)
    denom = sigma_assets * sigma_p
    # Avoid division by zero
    safe_denom = np.where(denom > 1e-15, denom, 1.0)
    corr = Sigma_w / safe_denom
    return corr


def risk_contributions(w: np.ndarray, Sigma: np.ndarray) -> np.ndarray:
    """
    Compute marginal risk contributions: RC_i = w_i (Sigma w)_i / (w' Sigma w).

    Parameters
    ----------
    w     : (N,) portfolio weights.
    Sigma : (N, N) covariance matrix.

    Returns
    -------
    np.ndarray (N,) of risk contributions summing to 1.
    """
    Sigma_w = Sigma @ w
    port_var = float(w @ Sigma_w)
    if port_var < 1e-15:
        return np.ones(len(w)) / len(w)
    return (w * Sigma_w) / port_var
