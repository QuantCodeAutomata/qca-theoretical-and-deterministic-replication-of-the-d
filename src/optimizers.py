"""
Portfolio optimization routines: EW, ERC, MV, MDP.

Primary solver: cvxpy (OSQP/ECOS) — Context7 confirmed.
ERC: custom risk-parity solver — Context7 found no direct library equivalent
     for exact equal-RC formulation matching paper Eq. conventions.
"""

from typing import Optional
import numpy as np
import cvxpy as cp
from scipy.optimize import minimize


# ---------------------------------------------------------------------------
# Equal Weight
# ---------------------------------------------------------------------------

def ew_weights(N: int) -> np.ndarray:
    """
    Equal-weight portfolio: w_i = 1/N for all i.

    Parameters
    ----------
    N : Number of assets.

    Returns
    -------
    np.ndarray (N,) of equal weights.
    """
    return np.ones(N) / N


# ---------------------------------------------------------------------------
# Minimum Variance
# ---------------------------------------------------------------------------

def mv_qp(
    Sigma: np.ndarray,
    max_weight: Optional[float] = None,
    A_region: Optional[np.ndarray] = None,
    b_region: Optional[np.ndarray] = None,
    w_prev: Optional[np.ndarray] = None,
    turnover_penalty: float = 0.0,
) -> np.ndarray:
    """
    Solve the long-only minimum-variance portfolio:

        min  (1/2) w' Sigma w  (+  turnover_penalty * ||w - w_prev||_2^2)
        s.t. w >= 0
             sum(w) = 1
             w_i <= max_weight  (if provided)
             A_region @ w <= b_region  (if provided)

    Using cvxpy — Context7 confirmed.

    Parameters
    ----------
    Sigma          : (N, N) positive semi-definite covariance matrix.
    max_weight     : Optional per-asset upper bound on weight.
    A_region       : Optional (R, N) matrix for regional exposure constraints.
    b_region       : Optional (R,) RHS for regional constraints.
    w_prev         : (N,) previous weights for turnover penalty (drifted).
    turnover_penalty: Ridge-style turnover penalty coefficient (eta).

    Returns
    -------
    np.ndarray (N,) of optimal weights summing to 1.
    """
    N = Sigma.shape[0]
    w = cp.Variable(N)
    # psd_wrap tells CVXPY the matrix is already verified PSD, skipping ARPACK check
    Sigma_psd = cp.psd_wrap(Sigma)
    # Base objective
    objective_expr = 0.5 * cp.quad_form(w, Sigma_psd)
    if turnover_penalty > 0 and w_prev is not None:
        diff = w - w_prev
        objective_expr = objective_expr + turnover_penalty * cp.sum_squares(diff)

    constraints = [w >= 0, cp.sum(w) == 1]
    if max_weight is not None:
        constraints.append(w <= max_weight)
    if A_region is not None and b_region is not None:
        constraints.append(A_region @ w <= b_region)

    prob = cp.Problem(cp.Minimize(objective_expr), constraints)
    prob.solve(solver=cp.OSQP, eps_abs=1e-9, eps_rel=1e-9, max_iter=10000, verbose=False)
    if w.value is None:
        prob.solve(solver=cp.SCS, verbose=False)
    if w.value is None:
        raise RuntimeError("MV optimization failed to converge.")
    result = np.array(w.value, dtype=float)
    result = np.clip(result, 0, None)
    result /= result.sum()
    return result


# ---------------------------------------------------------------------------
# Most Diversified Portfolio via equivalent QP
# ---------------------------------------------------------------------------

def mdp_qp(
    Sigma: np.ndarray,
    sigma: np.ndarray,
    max_weight: Optional[float] = None,
    A_region: Optional[np.ndarray] = None,
    b_region: Optional[np.ndarray] = None,
    w_prev: Optional[np.ndarray] = None,
    turnover_penalty: float = 0.0,
) -> np.ndarray:
    """
    Solve the long-only Most Diversified Portfolio (MDP) via the equivalent QP:

        min  (1/2) z' Sigma z
        s.t. z >= 0
             sigma' z = 1

    Then normalize: w = z / sum(z).

    This is the Charnes-Cooper homogeneous reformulation of max DR(w).
    — Custom: Context7 found no direct library equivalent for this exact
      QP reformulation (paper equivalent formulation).

    When empirical constraints (max_weight, regional) are provided, the
    natural approach is:
    1. Solve the normalized QP (sigma'z=1) for unconstrained MDP.
    2. Rescale z -> w = z/sum(z) and verify constraints.
    3. If constraints are violated, solve the constrained DR-maximization
       directly on the simplex via nonlinear optimization.

    Parameters
    ----------
    Sigma          : (N, N) covariance matrix.
    sigma          : (N,) asset volatilities.
    max_weight     : Optional per-asset upper bound.
    A_region       : Optional regional constraint matrix (R, N).
    b_region       : Optional regional constraint RHS (R,).
    w_prev         : (N,) previous weights for turnover penalty.
    turnover_penalty: Turnover penalty coefficient.

    Returns
    -------
    np.ndarray (N,) normalized MDP weights.
    """
    N = Sigma.shape[0]
    has_extra_constraints = (
        max_weight is not None
        or A_region is not None
        or turnover_penalty > 0
    )

    if not has_extra_constraints:
        # Pure equivalent QP formulation (paper's theoretical baseline)
        z = cp.Variable(N)
        Sigma_psd = cp.psd_wrap(Sigma)  # skip ARPACK PSD-check for large N
        constraints = [z >= 0, sigma @ z == 1]
        prob = cp.Problem(cp.Minimize(0.5 * cp.quad_form(z, Sigma_psd)), constraints)
        prob.solve(
            solver=cp.OSQP,
            eps_abs=1e-10, eps_rel=1e-10,
            max_iter=50000,
            polish=True,          # OSQP refinement step → near-machine accuracy
            polish_refine_iter=5,
            verbose=False,
        )
        if z.value is None:
            prob.solve(solver=cp.ECOS, verbose=False)
        if z.value is None:
            prob.solve(solver=cp.SCS, verbose=False)
        if z.value is None:
            raise RuntimeError("MDP QP failed to converge.")
        z_val = np.clip(np.array(z.value, dtype=float), 0, None)
        z_sum = z_val.sum()
        if z_sum < 1e-12:
            raise RuntimeError("MDP QP returned near-zero solution.")
        return z_val / z_sum
    else:
        # Constrained MDP: solve DR maximization on simplex directly
        return _mdp_direct(Sigma, sigma, max_weight, A_region, b_region, w_prev, turnover_penalty)


def _mdp_direct(
    Sigma: np.ndarray,
    sigma: np.ndarray,
    max_weight: Optional[float],
    A_region: Optional[np.ndarray],
    b_region: Optional[np.ndarray],
    w_prev: Optional[np.ndarray],
    turnover_penalty: float,
) -> np.ndarray:
    """
    Solve constrained MDP directly via scipy nonlinear optimizer.

    Objective: maximize DR(w) = (sigma @ w) / sqrt(w @ Sigma @ w)
    Subject to: simplex + optional extra constraints.

    Custom — Context7 found no library equivalent for constrained DR maximization.
    """
    N = Sigma.shape[0]

    def neg_dr(w_raw):
        """Negative DR (to minimize = maximize DR)."""
        wav = float(sigma @ w_raw)
        pv = float(np.sqrt(max(w_raw @ Sigma @ w_raw, 1e-30)))
        penalty = 0.0
        if turnover_penalty > 0 and w_prev is not None:
            penalty = turnover_penalty * float(np.sum((w_raw - w_prev) ** 2))
        return -(wav / pv) + penalty

    def neg_dr_grad(w_raw):
        """Gradient of negative DR."""
        wav = float(sigma @ w_raw)
        Sw = Sigma @ w_raw
        pv2 = max(float(w_raw @ Sw), 1e-30)
        pv = np.sqrt(pv2)
        # d/dw (wav/pv) = sigma/pv - wav * Sw / (pv^3)
        grad = -(sigma / pv - wav * Sw / (pv ** 3))
        if turnover_penalty > 0 and w_prev is not None:
            grad += 2 * turnover_penalty * (w_raw - w_prev)
        return grad

    # Start from equal-weight or w_prev
    w0 = np.ones(N) / N if w_prev is None else np.clip(w_prev, 1e-6, 1)

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    bounds = [(0, max_weight if max_weight else 1.0)] * N

    if A_region is not None and b_region is not None:
        for r in range(A_region.shape[0]):
            r_ = r  # capture
            constraints.append({
                "type": "ineq",
                "fun": lambda w, r=r_: b_region[r] - A_region[r] @ w,
            })

    result = minimize(
        neg_dr,
        w0,
        jac=neg_dr_grad,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 2000},
    )
    w_opt = np.clip(result.x, 0, None)
    s = w_opt.sum()
    if s < 1e-12:
        return np.ones(N) / N
    return w_opt / s


# ---------------------------------------------------------------------------
# Equal Risk Contribution
# ---------------------------------------------------------------------------

def erc_optimizer(
    Sigma: np.ndarray,
    tol: float = 1e-12,
    max_iter: int = 10000,
) -> np.ndarray:
    """
    Solve the long-only Equal Risk Contribution (ERC) portfolio.

    Uses Spinu (2013) convex log-barrier reformulation:

        min   0.5 * x' Sigma x  -  sum_i log(x_i)
        s.t.  x_i > 0

    then normalise w = x / sum(x).  This is strictly convex and converges
    reliably for all N, because the unique minimiser satisfies the ERC
    first-order condition  Sigma x = mu * (1/x)  (elementwise).

    Reference: Spinu (2013) "An algorithm for computing risk parity weights".
    — Custom: Context7 found no direct library equivalent matching the
      paper's ERC definition under this exact formulation.

    Parameters
    ----------
    Sigma    : (N, N) positive semi-definite covariance matrix.
    tol      : Gradient-norm convergence tolerance.
    max_iter : Maximum L-BFGS-B iterations.

    Returns
    -------
    np.ndarray (N,) of ERC weights summing to 1.
    """
    N = Sigma.shape[0]

    if N == 2:
        return _erc_two_asset(Sigma)

    def _obj(x: np.ndarray) -> float:
        """Spinu log-barrier objective."""
        return 0.5 * float(x @ Sigma @ x) - float(np.sum(np.log(x)))

    def _grad(x: np.ndarray) -> np.ndarray:
        """Gradient of log-barrier objective: Sigma x - 1/x."""
        return Sigma @ x - 1.0 / x

    # Warm-start from equal weights scaled so that sigma'x ≈ 1
    x0 = np.ones(N) / N
    # Bounds: strictly positive; upper bound generous
    bounds = [(1e-12, None)] * N
    result = minimize(
        _obj,
        x0,
        jac=_grad,
        method="L-BFGS-B",
        bounds=bounds,
        options={"ftol": 1e-30, "gtol": tol, "maxiter": max_iter},
    )
    x_opt = np.clip(result.x, 1e-15, None)
    s = x_opt.sum()
    if s < 1e-12:
        return np.ones(N) / N
    return x_opt / s


def _erc_two_asset(Sigma: np.ndarray) -> np.ndarray:
    """
    Analytical two-asset ERC solution via 1D root finder.

    For N=2, RC_1 = RC_2 implies w_1*(Sigma w)_1 = w_2*(Sigma w)_2.
    Solved by bisection over w_1 in (0, 1).
    """
    from scipy.optimize import brentq

    s11, s12, s22 = Sigma[0, 0], Sigma[0, 1], Sigma[1, 1]

    def rc_diff(w1: float) -> float:
        w2 = 1.0 - w1
        Sw1 = s11 * w1 + s12 * w2
        Sw2 = s12 * w1 + s22 * w2
        var = w1 * Sw1 + w2 * Sw2
        if var < 1e-15:
            return 0.0
        return w1 * Sw1 / var - w2 * Sw2 / var

    try:
        w1_star = brentq(rc_diff, 1e-8, 1.0 - 1e-8, xtol=1e-14)
    except ValueError:
        w1_star = 0.5
    return np.array([w1_star, 1.0 - w1_star])


# ---------------------------------------------------------------------------
# KKT verification for MDP
# ---------------------------------------------------------------------------

def verify_mdp_kkt(
    w_mdp: np.ndarray,
    Sigma: np.ndarray,
    sigma: np.ndarray,
    atol: float = 1e-6,
) -> dict:
    """
    Verify MDP first-order KKT condition:

        Sigma w_MDP = c * sigma + lambda
        where c = sigma(w_MDP) / DR(w_MDP)
        and lambda_i >= 0, lambda_i * w_i = 0  (complementary slackness).

    Parameters
    ----------
    w_mdp : (N,) MDP weights.
    Sigma : (N, N) covariance matrix.
    sigma : (N,) asset volatilities.
    atol  : Tolerance for complementary slackness check.

    Returns
    -------
    dict with kkt_residual, lambda_, c, complementarity_ok, kkt_passed.
    """
    from src.diversification import portfolio_volatility, diversification_ratio

    pv = portfolio_volatility(w_mdp, Sigma)
    dr = diversification_ratio(w_mdp, sigma, Sigma)
    c = pv / dr  # = (w' Sigma w)^{1/2} / DR = <w|sigma> / DR^2 * DR = <w|sigma>/DR * 1
    # Actually c = sigma_p / DR = wav (since DR = wav/sigma_p => sigma_p = wav/DR)
    # Simpler: c = sigma_p / DR
    Sigma_w = Sigma @ w_mdp
    lambda_ = Sigma_w - c * sigma
    # Complementarity: lambda_i >= 0 and lambda_i * w_i ≈ 0
    active = w_mdp > atol
    inactive = ~active
    compl_active = np.max(np.abs(lambda_[active])) if active.any() else 0.0
    compl_inactive = np.min(lambda_[inactive]) if inactive.any() else 0.0
    kkt_residual = compl_active
    complementarity_ok = (compl_active < atol) and (compl_inactive >= -atol)
    return {
        "c": c,
        "lambda_": lambda_,
        "kkt_residual_active": compl_active,
        "lambda_inactive_min": compl_inactive,
        "complementarity_ok": complementarity_ok,
        "kkt_passed": kkt_residual < atol,
    }
