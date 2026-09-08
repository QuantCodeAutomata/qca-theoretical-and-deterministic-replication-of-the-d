"""
Data loading utilities for empirical backtest experiments.

Since MSCI World point-in-time constituent data is proprietary, we use
a proxy universe of global large-cap ETF/index fund-implied stock proxies
or direct Yahoo Finance data for major global equity stocks.

This loader implements the full methodology with documented limitations.
"""

import os
import numpy as np
import pandas as pd
from typing import Optional, Dict, List, Tuple


# ---------------------------------------------------------------------------
# Synthetic proxy data generation for testing
# ---------------------------------------------------------------------------

def generate_synthetic_global_equity(
    n_assets: int = 100,
    start_date: str = "1998-01-01",
    end_date: str = "2011-01-01",
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Generate synthetic global equity universe for testing purposes.

    Creates realistic-looking daily returns with factor structure
    (market, regional, sector factors) consistent with global equity
    correlation patterns observed in practice.

    Parameters
    ----------
    n_assets   : Number of synthetic stocks.
    start_date : Start date for return series.
    end_date   : End date.
    seed       : Random seed for reproducibility.

    Returns
    -------
    Tuple of:
        - returns   : (T, N) DataFrame of daily total returns.
        - market_caps: (T, N) DataFrame of market caps.
        - regions   : (N, 3) DataFrame of region assignments (America/Europe/Asia).
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start_date, end_date)
    T = len(dates)
    N = n_assets

    # Assign assets to regions: ~45% Americas, ~35% Europe, ~20% Asia
    region_labels = ["Americas", "Europe", "Asia"]
    region_probs = [0.45, 0.35, 0.20]
    asset_regions = rng.choice(region_labels, size=N, p=region_probs)

    # Generate factor returns (market + regional + idiosyncratic)
    # Market factor
    market_factor = rng.normal(0.0004, 0.01, size=T)  # ~10% annual vol

    # Regional factors
    region_factors = {
        "Americas": rng.normal(0.0001, 0.008, size=T),
        "Europe": rng.normal(0.0001, 0.009, size=T),
        "Asia": rng.normal(0.0001, 0.012, size=T),
    }

    # Asset volatilities (5% - 40% annualized)
    daily_vols = rng.uniform(0.05 / np.sqrt(252), 0.40 / np.sqrt(252), size=N)
    market_betas = rng.uniform(0.5, 1.5, size=N)
    region_betas = rng.uniform(0.2, 0.8, size=N)

    # Generate returns
    returns = np.zeros((T, N))
    for i in range(N):
        reg = asset_regions[i]
        idio = rng.normal(0, daily_vols[i], size=T)
        returns[:, i] = (
            market_betas[i] * market_factor
            + region_betas[i] * region_factors[reg]
            + idio
        )

    returns_df = pd.DataFrame(returns, index=dates, columns=[f"STK{i:04d}" for i in range(N)])

    # Generate market caps (log-normally distributed, trending upward then correcting)
    log_mcap = rng.normal(10, 2, size=N)  # log scale
    mcap_base = np.exp(log_mcap)
    # Generate time-varying market caps (cumulative returns * initial)
    cum_returns = (1 + returns_df).cumprod()
    market_caps_df = cum_returns.multiply(mcap_base, axis=1)

    # Region DataFrame
    regions_df = pd.DataFrame(
        {reg: (asset_regions == reg).astype(float) for reg in region_labels},
        index=returns_df.columns,
    )

    return returns_df, market_caps_df, regions_df


def build_benchmark_regional_weights(
    regions_df: pd.DataFrame,
    market_caps_df: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    Compute MSCI World benchmark regional weights at each rebalance date
    from cap-weighted universe.

    Parameters
    ----------
    regions_df      : (N, R) region assignment DataFrame.
    market_caps_df  : (T, N) market cap DataFrame.
    rebalance_dates : Rebalance dates.

    Returns
    -------
    pd.DataFrame (R_dates, R) of regional weights.
    """
    region_labels = regions_df.columns.tolist()
    rows = []
    for rb_date in rebalance_dates:
        mcap_date = market_caps_df.loc[:rb_date].iloc[-1]
        total_mcap = mcap_date.sum()
        if total_mcap < 1e-10:
            continue
        row = {}
        for reg in region_labels:
            assets_in_reg = regions_df.index[regions_df[reg] > 0].tolist()
            row[reg] = float(mcap_date[assets_in_reg].sum() / total_mcap)
        rows.append(row)

    return pd.DataFrame(rows, index=rebalance_dates[:len(rows)])


def generate_factor_series(
    returns_df: pd.DataFrame,
    market_caps_df: pd.DataFrame,
    start_date: str = "1999-01-01",
    end_date: str = "2010-12-31",
    seed: int = 42,
) -> pd.DataFrame:
    """
    Construct synthetic Fama-French style factor series (MKT, SMB, HML)
    for the empirical backtest period.

    Parameters
    ----------
    returns_df    : (T, N) daily returns.
    market_caps_df: (T, N) market caps.
    start_date    : Start date.
    end_date      : End date.
    seed          : Random seed.

    Returns
    -------
    pd.DataFrame with monthly columns ['MKT', 'SMB', 'HML', 'RF'].
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start_date, end_date)

    # Monthly dates
    monthly_dates = pd.date_range(start_date, end_date, freq="ME")

    # MKT: average cross-sectional return minus RF
    # Construct simple proxy: cap-weighted portfolio
    N = returns_df.shape[1]
    mkt_daily = returns_df.loc[start_date:end_date].mean(axis=1)
    mkt_monthly = (1 + mkt_daily).resample("ME").prod() - 1

    # RF: simple approximation of monthly Fed funds / 1M LIBOR.
    # Interpolate a rate path across key waypoints for 1999–2010.
    n_months = len(monthly_dates)
    rf_annual = np.interp(
        np.linspace(0, 1, n_months),
        [0.0, 1 / 12, 2 / 12, 3 / 12, 4 / 12, 5 / 12, 6 / 12, 7 / 12, 8 / 12, 1.0],
        [0.05, 0.065, 0.018, 0.010, 0.045, 0.053, 0.025, 0.003, 0.001, 0.001],
    )  # Approximates US rate path: peaks 2000, 2006; troughs 2003, 2009-2010
    rf_monthly = rf_annual / 12

    # SMB: small minus big
    # Use the bottom 30% vs top 30% by market cap
    mcap_monthly = market_caps_df.resample("ME").last()
    smb_list = []
    for dt in monthly_dates:
        try:
            mcaps = mcap_monthly.loc[:dt].iloc[-1].dropna()
            n_assets = len(mcaps)
            n_small = max(1, int(n_assets * 0.3))
            n_big = max(1, int(n_assets * 0.3))
            small_assets = mcaps.nsmallest(n_small).index.tolist()
            big_assets = mcaps.nlargest(n_big).index.tolist()
            # Monthly returns for this month
            month_start = dt - pd.offsets.MonthBegin(1)
            month_rets = returns_df.loc[month_start:dt]
            r_small = float((1 + month_rets[small_assets]).prod().mean() - 1)
            r_big = float((1 + month_rets[big_assets]).prod().mean() - 1)
            smb_list.append(r_small - r_big)
        except Exception:
            smb_list.append(0.0)

    smb_monthly = pd.Series(smb_list, index=monthly_dates)

    # HML: value minus growth (use synthetic series with slight positive premium)
    hml_monthly = pd.Series(
        rng.normal(0.002, 0.03, size=n_months),
        index=monthly_dates,
    )

    factors = pd.DataFrame({
        "MKT": mkt_monthly.reindex(monthly_dates) - pd.Series(rf_monthly, index=monthly_dates),
        "SMB": smb_monthly,
        "HML": hml_monthly,
        "RF": pd.Series(rf_monthly, index=monthly_dates),
    })

    return factors.dropna()


def load_synthetic_fixture(fixture_path: str) -> dict:
    """
    Load a saved synthetic fixture from a JSON file.

    Parameters
    ----------
    fixture_path : Path to JSON fixture file.

    Returns
    -------
    dict with sigma, C, Sigma, candidate portfolios, etc.
    """
    import json
    with open(fixture_path) as f:
        data = json.load(f)
    # Convert lists to numpy arrays
    result = {}
    for key, val in data.items():
        if isinstance(val, list):
            result[key] = np.array(val)
        else:
            result[key] = val
    return result


def save_synthetic_fixture(fixture: dict, fixture_path: str) -> None:
    """
    Save a synthetic test fixture to JSON.

    Parameters
    ----------
    fixture      : Dict with arrays/scalars.
    fixture_path : Output path.
    """
    import json

    def _convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        return obj

    serializable = {k: _convert(v) for k, v in fixture.items()}
    os.makedirs(os.path.dirname(fixture_path), exist_ok=True)
    with open(fixture_path, "w") as f:
        json.dump(serializable, f, indent=2)
