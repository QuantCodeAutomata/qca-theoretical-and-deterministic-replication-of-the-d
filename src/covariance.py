"""
Covariance matrix construction and estimation utilities.

Custom implementations — Context7 confirmed no library equivalent
for the paper-specific PSD shrinkage and synthetic fixture generation.
"""

import numpy as np
import pandas as pd


def make_covariance(sigma: np.ndarray, C: np.ndarray) -> np.ndarray:
    """
    Construct covariance matrix from volatilities and correlation matrix.

        Sigma = diag(sigma) @ C @ diag(sigma)

    Parameters
    ----------
    sigma : (N,) array of asset volatilities (positive).
    C     : (N, N) correlation matrix (symmetric, ones on diagonal, PSD).

    Returns
    -------
    np.ndarray (N, N) covariance matrix.
    """
    D = np.diag(sigma)
    return D @ C @ D


def random_positive_definite(
    N: int,
    vol_min: float = 0.05,
    vol_max: float = 0.40,
    rng: np.random.Generator = None,
    eps: float = 1e-4,
) -> tuple:
    """
    Generate a random well-conditioned positive-definite covariance matrix.

    Approach:
    1. Sample a random N×N matrix A and compute raw_cov = A @ A.T / N.
    2. Add a ridge of max(eps, 0.1) * trace(raw_cov) / N to ensure the
       condition number stays below ~100, avoiding astronomically large DRs
       that make the nonlinear cross-check unreliable.
    3. Normalise to a proper correlation matrix C.
    4. Scale by random annualised volatilities sigma.

    Parameters
    ----------
    N       : Number of assets.
    vol_min : Minimum annual volatility.
    vol_max : Maximum annual volatility.
    rng     : Numpy random generator (for reproducibility).
    eps     : Minimum ridge multiplier (relative to mean variance).

    Returns
    -------
    Tuple (sigma, C, Sigma) where:
        sigma : (N,) volatilities.
        C     : (N, N) correlation matrix.
        Sigma : (N, N) covariance matrix.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    sigma = rng.uniform(vol_min, vol_max, size=N)

    # Full-rank factor matrix → well-conditioned raw covariance
    A = rng.standard_normal((N, N))
    raw_cov = A @ A.T / N
    # Ridge: at least 10% of mean variance → condition number < ~100
    ridge = max(eps, 0.10) * np.trace(raw_cov) / N
    raw_cov += ridge * np.eye(N)

    # Normalise to correlation matrix
    d = np.sqrt(np.diag(raw_cov))
    C = raw_cov / np.outer(d, d)
    np.fill_diagonal(C, 1.0)

    Sigma = make_covariance(sigma, C)
    return sigma, C, Sigma


def validate_covariance(Sigma: np.ndarray, tol: float = 1e-10) -> dict:
    """
    Check symmetry and positive semi-definiteness of a covariance matrix.

    Parameters
    ----------
    Sigma : (N, N) matrix to validate.
    tol   : Tolerance for eigenvalue non-negativity check.

    Returns
    -------
    dict with keys: symmetric, psd, min_eigenvalue, max_eigenvalue.
    """
    sym_err = float(np.max(np.abs(Sigma - Sigma.T)))
    eigenvalues = np.linalg.eigvalsh(Sigma)
    return {
        "symmetric": sym_err < tol,
        "psd": bool(eigenvalues.min() >= -tol),
        "min_eigenvalue": float(eigenvalues.min()),
        "max_eigenvalue": float(eigenvalues.max()),
        "symmetry_error": sym_err,
    }


def psd_shrink_correlation(C: np.ndarray, shrinkage: float = 0.5) -> np.ndarray:
    """
    Shrink correlation matrix toward the identity matrix:

        C_PSD = (1 - shrinkage) * C + shrinkage * I

    This guarantees positive definiteness and reduces estimation noise.
    The paper uses shrinkage = 0.5.

    Custom — Context7 found no library equivalent for this exact paper formula.

    Parameters
    ----------
    C          : (N, N) correlation matrix.
    shrinkage  : Fraction toward identity (0 = no shrinkage, 1 = identity).

    Returns
    -------
    np.ndarray (N, N) shrunk correlation matrix.
    """
    N = C.shape[0]
    C_shrunk = (1 - shrinkage) * C + shrinkage * np.eye(N)
    np.fill_diagonal(C_shrunk, 1.0)  # Ensure exact diagonal of 1
    return C_shrunk


def sample_covariance(returns: pd.DataFrame, min_obs: int = 20) -> tuple:
    """
    Compute sample covariance and derived statistics from a returns DataFrame.

    Parameters
    ----------
    returns : (T, N) DataFrame of daily returns.
    min_obs : Minimum number of observations required per asset.

    Returns
    -------
    Tuple (sigma, C, Sigma) where:
        sigma : (N,) annualized volatilities (daily * sqrt(252)).
        C     : (N, N) sample correlation matrix.
        Sigma : (N, N) annualized covariance matrix.
    """
    # Drop assets with insufficient history
    valid = returns.count() >= min_obs
    returns = returns.loc[:, valid]

    daily_cov = returns.cov()
    daily_vol = np.sqrt(np.diag(daily_cov.values))

    # Annualize
    sigma = daily_vol * np.sqrt(252)
    Sigma = daily_cov.values * 252
    d = np.sqrt(np.diag(Sigma))
    safe_d = np.where(d > 1e-15, d, 1.0)
    C = Sigma / np.outer(safe_d, safe_d)
    np.fill_diagonal(C, 1.0)

    return sigma, C, Sigma, returns.columns.tolist()
