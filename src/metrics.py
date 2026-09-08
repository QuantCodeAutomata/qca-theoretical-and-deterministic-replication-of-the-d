"""
Performance metrics for portfolio return series.

Custom implementations matching the paper's Exhibit 1/2 metric definitions.
"""

import numpy as np
import pandas as pd
from typing import Optional


def annualized_return(returns: pd.Series, freq: str = "daily") -> float:
    """
    Compute annualized compounded return.

    Parameters
    ----------
    returns : Simple return series (not log).
    freq    : 'daily' (252 trading days) or 'monthly' (12 months).

    Returns
    -------
    float Annualized compounded return.
    """
    periods_per_year = 252 if freq == "daily" else 12
    T = len(returns)
    cumulative = (1 + returns).prod()
    return float(cumulative ** (periods_per_year / T) - 1)


def annualized_volatility(returns: pd.Series, freq: str = "daily") -> float:
    """
    Compute annualized volatility (standard deviation of returns).

    Parameters
    ----------
    returns : Simple return series.
    freq    : 'daily' (sqrt(252)) or 'monthly' (sqrt(12)).

    Returns
    -------
    float Annualized volatility.
    """
    scale = np.sqrt(252) if freq == "daily" else np.sqrt(12)
    return float(returns.std() * scale)


def annualized_sharpe(
    returns: pd.Series,
    rf: Optional[pd.Series] = None,
    freq: str = "daily",
) -> float:
    """
    Compute annualized Sharpe ratio.

    Sharpe = annualized_excess_return / annualized_volatility.

    Parameters
    ----------
    returns : Simple return series.
    rf      : Risk-free simple return series (same frequency). If None, uses 0.
    freq    : 'daily' or 'monthly'.

    Returns
    -------
    float Annualized Sharpe ratio.
    """
    excess = returns if rf is None else returns - rf
    scale = np.sqrt(252) if freq == "daily" else np.sqrt(12)
    vol = float(excess.std())
    if vol < 1e-15:
        return 0.0
    return float(excess.mean() / vol * scale)


def annualized_tracking_error(
    returns: pd.Series,
    benchmark_returns: pd.Series,
    freq: str = "daily",
) -> float:
    """
    Compute annualized tracking error (active risk).

    TE = annualized std of (portfolio returns - benchmark returns).

    Parameters
    ----------
    returns           : Portfolio simple return series.
    benchmark_returns : Benchmark simple return series (same dates).
    freq              : 'daily' or 'monthly'.

    Returns
    -------
    float Annualized tracking error.
    """
    active = returns - benchmark_returns
    return annualized_volatility(active, freq=freq)


def one_way_turnover(w_target: np.ndarray, w_pretrade: np.ndarray) -> float:
    """
    Compute one-way turnover: 0.5 * sum_i |w_target_i - w_pretrade_i|.

    Parameters
    ----------
    w_target   : (N,) target portfolio weights after rebalance.
    w_pretrade : (N,) portfolio weights before rebalance (drifted).

    Returns
    -------
    float One-way turnover (between 0 and 1).
    """
    return 0.5 * float(np.sum(np.abs(w_target - w_pretrade)))


def average_holding_count(weights_history: pd.DataFrame, threshold: float = 1e-6) -> float:
    """
    Compute average number of active holdings across rebalance dates.

    Parameters
    ----------
    weights_history : (T_rebal, N) DataFrame of weights at each rebalance.
    threshold       : Weight threshold for counting an asset as active.

    Returns
    -------
    float Average number of holdings > threshold.
    """
    return float((weights_history > threshold).sum(axis=1).mean())


def compute_performance_table(
    daily_returns: pd.DataFrame,
    monthly_returns: pd.DataFrame,
    benchmark_col: str = "MKT",
    rf_daily: Optional[pd.Series] = None,
    rf_monthly: Optional[pd.Series] = None,
    ex_ante_dr: Optional[pd.DataFrame] = None,
    weights_history: Optional[pd.DataFrame] = None,
    turnover_history: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Compute Exhibit 1-style performance table for multiple strategies.

    Parameters
    ----------
    daily_returns   : (T, S) DataFrame of daily returns per strategy.
    monthly_returns : (T_m, S) DataFrame of monthly returns per strategy.
    benchmark_col   : Column name for benchmark (for tracking error).
    rf_daily        : Daily risk-free returns (optional).
    rf_monthly      : Monthly risk-free returns (optional).
    ex_ante_dr      : (T_rebal, S) ex-ante DR per rebalance (optional).
    weights_history : Dict of (T_rebal, N) DataFrames per strategy (optional).
    turnover_history: (T_rebal, S) one-way turnover per rebalance (optional).

    Returns
    -------
    pd.DataFrame Performance summary table.
    """
    strategies = daily_returns.columns.tolist()
    rows = []

    for strat in strategies:
        d_ret = daily_returns[strat].dropna()
        m_ret = monthly_returns[strat].dropna()

        ann_ret = annualized_return(m_ret, freq="monthly")
        vol_monthly = annualized_volatility(m_ret, freq="monthly")
        vol_daily = annualized_volatility(d_ret, freq="daily")

        # Sharpe
        rf_d = rf_daily if rf_daily is not None else pd.Series(0, index=d_ret.index)
        rf_m = rf_monthly if rf_monthly is not None else pd.Series(0, index=m_ret.index)
        rf_d_aligned = rf_d.reindex(d_ret.index).fillna(0)
        rf_m_aligned = rf_m.reindex(m_ret.index).fillna(0)
        sharpe_daily = annualized_sharpe(d_ret, rf_d_aligned, freq="daily")
        sharpe_monthly = annualized_sharpe(m_ret, rf_m_aligned, freq="monthly")

        # Tracking error
        if benchmark_col in daily_returns.columns and strat != benchmark_col:
            bm = daily_returns[benchmark_col].reindex(d_ret.index).fillna(0)
            te_daily = annualized_tracking_error(d_ret, bm, freq="daily")
        else:
            te_daily = 0.0

        # Turnover
        if turnover_history is not None and strat in turnover_history.columns:
            # Annualized: multiply semiannual turnover by 2 for annual
            avg_turn = float(turnover_history[strat].mean()) * 2
        else:
            avg_turn = np.nan

        # DR
        if ex_ante_dr is not None and strat in ex_ante_dr.columns:
            avg_dr = float(ex_ante_dr[strat].mean())
        else:
            avg_dr = np.nan

        # Holdings
        if weights_history is not None and strat in weights_history:
            avg_holdings = average_holding_count(weights_history[strat])
        else:
            avg_holdings = np.nan

        rows.append({
            "Strategy": strat,
            "Return (ann.)": f"{ann_ret:.1%}",
            "Vol (monthly)": f"{vol_monthly:.1%}",
            "Vol (daily)": f"{vol_daily:.1%}",
            "Sharpe (monthly)": f"{sharpe_monthly:.2f}",
            "Sharpe (daily)": f"{sharpe_daily:.2f}",
            "TE (daily)": f"{te_daily:.1%}",
            "Turnover (1-way)": f"{avg_turn:.0%}" if not np.isnan(avg_turn) else "N/A",
            "DR (avg)": f"{avg_dr:.2f}" if not np.isnan(avg_dr) else "N/A",
            "Holdings (avg)": f"{avg_holdings:.0f}" if not np.isnan(avg_holdings) else "N/A",
        })

    return pd.DataFrame(rows).set_index("Strategy")
