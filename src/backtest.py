"""
Backtest engine for semiannual rebalancing portfolio strategies.

Handles: universe construction, portfolio weight computation,
drift, return generation, performance aggregation.

Custom — Context7 found no library equivalent that matches the paper's
exact semiannual rebalance protocol with region/cap constraints.
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, List, Callable
from src.covariance import sample_covariance, psd_shrink_correlation, make_covariance
from src.optimizers import ew_weights, mv_qp, mdp_qp, erc_optimizer
from src.diversification import diversification_ratio, risk_contributions


# ---------------------------------------------------------------------------
# Rebalance schedule
# ---------------------------------------------------------------------------

def get_rebalance_dates(
    start_year: int = 1999,
    end_year: int = 2010,
    months: tuple = (5, 11),  # May and November (end of month)
) -> pd.DatetimeIndex:
    """
    Generate semiannual rebalance dates at end of May and November.

    Parameters
    ----------
    start_year : First year.
    end_year   : Last year (inclusive).
    months     : Tuple of month numbers for rebalance.

    Returns
    -------
    pd.DatetimeIndex of rebalance dates.
    """
    dates = []
    for year in range(start_year, end_year + 1):
        for month in months:
            # End of month
            last_day = pd.Timestamp(year, month, 1) + pd.offsets.MonthEnd(0)
            dates.append(last_day)
    return pd.DatetimeIndex(sorted(dates))


# ---------------------------------------------------------------------------
# Universe construction
# ---------------------------------------------------------------------------

def select_universe(
    all_returns: pd.DataFrame,
    market_caps: pd.DataFrame,
    rebalance_date: pd.Timestamp,
    history_days: int = 126,  # ~6 months
    top_fraction: float = 0.5,
) -> List[str]:
    """
    Select investment universe at a rebalance date.

    Rule: From all available assets, remove those with < history_days
    observations in the past year. Then select the top top_fraction by
    market cap as of rebalance_date.

    Parameters
    ----------
    all_returns    : (T, N) DataFrame of daily returns.
    market_caps    : (T, N) DataFrame of market caps (or single-date).
    rebalance_date : The rebalance date.
    history_days   : Minimum history in trading days (~6 months = 126).
    top_fraction   : Fraction to retain by market cap.

    Returns
    -------
    List of selected ticker names.
    """
    # History window: 1 year before rebalance
    start_history = rebalance_date - pd.DateOffset(years=1)
    hist_data = all_returns.loc[start_history:rebalance_date]

    # Count observations per asset
    obs_count = hist_data.count()
    eligible = obs_count[obs_count >= history_days].index.tolist()

    if len(eligible) == 0:
        return []

    # Get market caps at rebalance date
    if isinstance(market_caps, pd.DataFrame):
        mcap_date = market_caps.loc[:rebalance_date].iloc[-1]
        mcap_eligible = mcap_date[eligible].dropna()
    else:
        mcap_eligible = pd.Series(1.0, index=eligible)

    # Select top fraction by market cap
    n_select = max(1, int(len(mcap_eligible) * top_fraction))
    selected = mcap_eligible.nlargest(n_select).index.tolist()
    return selected


# ---------------------------------------------------------------------------
# Core backtest loop
# ---------------------------------------------------------------------------

def run_backtest(
    daily_returns: pd.DataFrame,
    market_caps: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    methods: List[str],
    region_map: Optional[pd.DataFrame] = None,
    benchmark_weights: Optional[pd.DataFrame] = None,
    max_weight: float = 0.015,
    region_cap: float = 0.05,
    turnover_penalty: float = 0.0,
    shrinkage: float = 0.0,
    min_obs: int = 126,
) -> Dict:
    """
    Run a full semiannual rebalancing backtest for multiple strategies.

    Parameters
    ----------
    daily_returns      : (T, N) DataFrame of daily returns.
    market_caps        : (T, N) DataFrame of market caps.
    rebalance_dates    : Rebalance date index.
    methods            : List of strategy names: 'EW', 'ERC', 'MV', 'MDP', 'MKT2'.
    region_map         : (N, R) DataFrame mapping assets to regions (binary).
    benchmark_weights  : (T_rebal, R) DataFrame of benchmark regional weights.
    max_weight         : Per-asset weight cap for MV/MDP.
    region_cap         : Regional exposure cap above benchmark (e.g. 0.05 = 5pp).
    turnover_penalty   : Ridge penalty on portfolio drift for MV/MDP.
    shrinkage          : PSD shrinkage intensity (0 = none, 0.5 = paper robustness).
    min_obs            : Minimum obs for history filter.

    Returns
    -------
    dict with:
        - 'daily_returns': pd.DataFrame of daily portfolio returns.
        - 'weights_history': dict of pd.DataFrames per method.
        - 'turnover_history': pd.DataFrame of semiannual turnover.
        - 'ex_ante_dr': pd.DataFrame of ex-ante DR per rebalance.
        - 'holdings_history': pd.DataFrame of active holdings count.
    """
    all_assets = daily_returns.columns.tolist()
    T = len(daily_returns)

    # Initialize storage
    port_returns = {m: pd.Series(dtype=float, name=m) for m in methods}
    weights_history = {m: [] for m in methods}
    turnover_hist = {m: [] for m in methods}
    ex_ante_dr_hist = {m: [] for m in methods}
    holdings_hist = {m: [] for m in methods}
    rebalance_dates_used = []

    # Previous weights (start from equal-weight small portfolios)
    prev_weights = {m: None for m in methods}

    for i, rb_date in enumerate(rebalance_dates):
        if i == len(rebalance_dates) - 1:
            next_rb = daily_returns.index[-1]
        else:
            next_rb = rebalance_dates[i + 1]

        # Select universe
        selected = select_universe(
            daily_returns, market_caps, rb_date,
            history_days=min_obs, top_fraction=0.5,
        )
        if len(selected) < 4:
            continue

        # Get historical return window for covariance
        hist_start = rb_date - pd.DateOffset(years=1)
        hist_returns = daily_returns.loc[hist_start:rb_date, selected].dropna(axis=1, how="any")
        if hist_returns.shape[1] < 4 or hist_returns.shape[0] < min_obs:
            continue

        selected = hist_returns.columns.tolist()
        N = len(selected)

        # Covariance estimation
        try:
            sigma, C, Sigma, _ = sample_covariance(hist_returns)
        except Exception:
            continue

        if shrinkage > 0:
            C = psd_shrink_correlation(C, shrinkage)
            Sigma = make_covariance(sigma, C)

        # Regional constraints
        A_region = None
        b_region = None
        if region_map is not None and benchmark_weights is not None:
            A_reg, b_reg = _build_region_constraints(
                selected, region_map, benchmark_weights,
                rb_date, region_cap,
            )
            if A_reg is not None:
                A_region = A_reg
                b_region = b_reg

        # Compute target weights per method
        rebalance_dates_used.append(rb_date)
        target_weights = {}

        for method in methods:
            prev_w = prev_weights.get(method)
            prev_w_aligned = (
                _align_weights(prev_w, selected, all_assets)
                if prev_w is not None else None
            )

            try:
                w = _compute_weights(
                    method, sigma, C, Sigma, N, selected,
                    daily_returns, market_caps, rb_date,
                    max_weight, A_region, b_region,
                    prev_w_aligned, turnover_penalty,
                )
            except Exception as e:
                print(f"[{rb_date.date()}] {method} optimization failed: {e}. Using EW.")
                w = ew_weights(N)

            target_weights[method] = pd.Series(w, index=selected)

        # Compute turnover and ex-ante DR
        for method in methods:
            w_new = target_weights[method]
            prev_full = prev_weights.get(method)

            if prev_full is not None:
                # Drift prev weights to current date
                w_prev_aligned = _align_weights(prev_full, selected, all_assets)
                # Approximate drift (for simplicity use undrifted previous weights)
                to = 0.5 * float(np.sum(np.abs(w_new.values - w_prev_aligned)))
                turnover_hist[method].append({"date": rb_date, "turnover": to})
            else:
                turnover_hist[method].append({"date": rb_date, "turnover": np.nan})

            # Ex-ante DR
            w_arr = w_new.values
            dr = diversification_ratio(w_arr, sigma, Sigma)
            ex_ante_dr_hist[method].append({"date": rb_date, "dr": dr})

            # Holdings
            n_hold = int((w_arr > 1e-6).sum())
            holdings_hist[method].append({"date": rb_date, "holdings": n_hold})

            # Save weights
            weights_history[method].append(pd.Series(w_new, name=rb_date))
            prev_weights[method] = w_new

        # Generate daily returns for this holding period
        hold_dates = daily_returns.loc[rb_date:next_rb].index[1:]  # exclude rebalance date itself
        if len(hold_dates) == 0:
            continue

        hold_returns_sub = daily_returns.loc[hold_dates, selected].fillna(0)
        for method in methods:
            w = target_weights[method].values
            port_ret = hold_returns_sub.values @ w
            new_series = pd.Series(port_ret, index=hold_dates, name=method)
            port_returns[method] = pd.concat([port_returns[method], new_series])

    # Compile results
    daily_ret_df = pd.DataFrame({m: port_returns[m] for m in methods}).sort_index()

    weights_dfs = {}
    for method in methods:
        if weights_history[method]:
            weights_dfs[method] = pd.DataFrame(weights_history[method])

    turn_df = pd.DataFrame({
        m: pd.DataFrame(turnover_hist[m]).set_index("date")["turnover"]
        if turnover_hist[m] else pd.Series(dtype=float)
        for m in methods
    })

    dr_df = pd.DataFrame({
        m: pd.DataFrame(ex_ante_dr_hist[m]).set_index("date")["dr"]
        if ex_ante_dr_hist[m] else pd.Series(dtype=float)
        for m in methods
    })

    hold_df = pd.DataFrame({
        m: pd.DataFrame(holdings_hist[m]).set_index("date")["holdings"]
        if holdings_hist[m] else pd.Series(dtype=float)
        for m in methods
    })

    return {
        "daily_returns": daily_ret_df,
        "weights_history": weights_dfs,
        "turnover_history": turn_df,
        "ex_ante_dr": dr_df,
        "holdings_history": hold_df,
    }


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _compute_weights(
    method: str,
    sigma: np.ndarray,
    C: np.ndarray,
    Sigma: np.ndarray,
    N: int,
    selected: list,
    daily_returns: pd.DataFrame,
    market_caps: pd.DataFrame,
    rb_date: pd.Timestamp,
    max_weight: float,
    A_region: Optional[np.ndarray],
    b_region: Optional[np.ndarray],
    prev_w: Optional[np.ndarray],
    turnover_penalty: float,
) -> np.ndarray:
    """Dispatch weight computation to appropriate optimizer."""
    if method == "EW":
        return ew_weights(N)

    elif method == "MKT2":
        # Cap-weighted over selected universe using latest market caps
        mcap_latest = market_caps.loc[:rb_date].iloc[-1]
        mcaps = mcap_latest.reindex(selected).fillna(0).values
        if mcaps.sum() < 1e-10:
            return ew_weights(N)
        return mcaps / mcaps.sum()

    elif method == "ERC":
        return erc_optimizer(Sigma)

    elif method == "MV":
        return mv_qp(
            Sigma,
            max_weight=max_weight,
            A_region=A_region,
            b_region=b_region,
            w_prev=prev_w,
            turnover_penalty=turnover_penalty,
        )

    elif method == "MDP":
        return mdp_qp(
            Sigma,
            sigma,
            max_weight=max_weight,
            A_region=A_region,
            b_region=b_region,
            w_prev=prev_w,
            turnover_penalty=turnover_penalty,
        )

    else:
        raise ValueError(f"Unknown method: {method}")


def _align_weights(
    prev_weights: pd.Series,
    current_assets: list,
    all_assets: list,
) -> np.ndarray:
    """
    Align previous weights to current asset list, filling 0 for new assets.

    Parameters
    ----------
    prev_weights   : Previous weights as pd.Series.
    current_assets : Current selected asset list.
    all_assets     : All possible assets.

    Returns
    -------
    np.ndarray aligned weights for current_assets.
    """
    aligned = prev_weights.reindex(current_assets).fillna(0).values
    s = aligned.sum()
    if s > 1e-10:
        aligned /= s  # Re-normalize after universe change
    else:
        aligned = np.ones(len(current_assets)) / len(current_assets)
    return aligned


def _build_region_constraints(
    selected: list,
    region_map: pd.DataFrame,
    benchmark_weights: pd.DataFrame,
    rb_date: pd.Timestamp,
    region_cap: float,
) -> tuple:
    """
    Build regional exposure constraint matrix A and RHS b.

    Constraint: A @ w <= b  (region exposures don't exceed benchmark + cap).

    Parameters
    ----------
    selected          : List of selected asset names.
    region_map        : (N_all, R) DataFrame mapping assets to regions (0/1 matrix).
    benchmark_weights : (T_rebal, R) DataFrame of benchmark regional weights.
    rb_date           : Rebalance date.
    region_cap        : Maximum active regional exposure above benchmark.

    Returns
    -------
    Tuple (A_region, b_region) or (None, None) if insufficient data.
    """
    try:
        # Get benchmark regional weights at this date
        bm_row = benchmark_weights.loc[:rb_date].iloc[-1]
        # Get region map for selected assets
        reg = region_map.loc[selected].fillna(0)
        A = reg.values.T  # shape (R, N)
        b = bm_row.values + region_cap  # shape (R,)
        return A, b
    except Exception:
        return None, None


def daily_to_monthly(daily_returns: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate daily returns to month-end monthly returns.

    Monthly return = product of (1 + daily_return) - 1.

    Parameters
    ----------
    daily_returns : (T, S) DataFrame of daily simple returns.

    Returns
    -------
    pd.DataFrame of monthly returns indexed by month-end dates.
    """
    monthly = (1 + daily_returns).resample("ME").prod() - 1
    return monthly
