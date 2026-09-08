"""
Experiment 3: Empirical backtest replication on MSCI World 1999-2010.

Since MSCI World point-in-time constituent data is proprietary, this
experiment uses a synthetic proxy universe that replicates the paper's
methodology (semiannual rebalance, universe construction, covariance
estimation, constrained MV/MDP) with documented data limitations.

The implementation is fully faithful to the methodology; users with
access to proprietary MSCI data can plug in their data loader.

Results saved to results/exp_3_*.
"""

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

sys.path.insert(0, "/workspace/project")

from src.backtest import (
    get_rebalance_dates,
    run_backtest,
    daily_to_monthly,
)
from src.metrics import compute_performance_table, annualized_return, annualized_volatility, annualized_sharpe
from src.diversification import diversification_ratio
from data.data_loader import (
    generate_synthetic_global_equity,
    build_benchmark_regional_weights,
    generate_factor_series,
)

import os
os.makedirs("results", exist_ok=True)

# ============================================================
# Experiment Parameters
# ============================================================

START_DATE = "1998-06-01"
END_DATE = "2010-12-31"
N_ASSETS = 200           # Number of synthetic global equity assets
MAX_WEIGHT = 0.015       # 1.5% per-stock cap
REGION_CAP = 0.05        # 5pp regional cap above benchmark
TURNOVER_PENALTY = 5.0   # Ridge penalty calibrated for ~1.5% TE vs unpenalized
SEED = 42


# ============================================================
# Data Generation
# ============================================================

def load_data() -> tuple:
    """
    Load/generate the global equity dataset.

    Returns (returns, market_caps, regions) DataFrames.
    NOTE: In production, replace with actual MSCI World point-in-time data.
    """
    print("  Generating synthetic global equity proxy data...")
    returns, market_caps, regions = generate_synthetic_global_equity(
        n_assets=N_ASSETS,
        start_date=START_DATE,
        end_date=END_DATE,
        seed=SEED,
    )
    print(f"  Universe: {returns.shape[1]} assets, "
          f"{returns.shape[0]} trading days ({returns.index[0].date()} to {returns.index[-1].date()})")
    return returns, market_caps, regions


# ============================================================
# MKT portfolio (benchmark)
# ============================================================

def compute_mkt_benchmark(
    returns: pd.DataFrame,
    market_caps: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
) -> pd.Series:
    """
    Construct cap-weighted market portfolio (MKT proxy for MSCI World).

    Parameters
    ----------
    returns        : (T, N) daily returns.
    market_caps    : (T, N) market caps.
    rebalance_dates: Semiannual rebalance dates.

    Returns
    -------
    pd.Series of daily MKT returns.
    """
    mkt_returns = []

    for i, rb_date in enumerate(rebalance_dates):
        next_rb = (
            rebalance_dates[i + 1]
            if i < len(rebalance_dates) - 1
            else returns.index[-1]
        )
        # Cap weights over all assets at rebalance
        mcap = market_caps.loc[:rb_date].iloc[-1].dropna()
        total = mcap.sum()
        if total < 1e-10:
            continue
        w = mcap / total
        # Daily returns for this period
        hold_dates = returns.loc[rb_date:next_rb].index[1:]
        if len(hold_dates) == 0:
            continue
        hold_returns = returns.loc[hold_dates].fillna(0)
        # Only use assets in w
        common = w.index.intersection(hold_returns.columns)
        port_ret = hold_returns[common].values @ w[common].values
        mkt_returns.append(pd.Series(port_ret, index=hold_dates, name="MKT"))

    if not mkt_returns:
        return pd.Series(dtype=float, name="MKT")
    return pd.concat(mkt_returns)


# ============================================================
# Main Backtest Runner
# ============================================================

def run_exp_3() -> dict:
    """Run the full empirical backtest and compute performance metrics."""
    print("\n" + "=" * 70)
    print("EXPERIMENT 3: Empirical Backtest — MSCI World Proxy 1999-2010")
    print("=" * 70)
    print("NOTE: Using synthetic proxy data (proprietary MSCI data unavailable).")
    print("      Methodology follows paper exactly; results are directional only.")

    # -------------------------------------------------------
    # 1. Load data
    # -------------------------------------------------------
    returns, market_caps, regions = load_data()

    # Filter to backtest period
    bt_returns = returns.loc["1999-01-01":"2010-12-31"]
    bt_mcaps = market_caps.loc["1999-01-01":"2010-12-31"]

    # -------------------------------------------------------
    # 2. Rebalance schedule
    # -------------------------------------------------------
    rebalance_dates = get_rebalance_dates(1999, 2010, months=(5, 11))
    rebalance_dates = rebalance_dates[rebalance_dates <= bt_returns.index[-1]]
    print(f"\n  Rebalance dates: {len(rebalance_dates)} dates "
          f"({rebalance_dates[0].date()} to {rebalance_dates[-1].date()})")

    # -------------------------------------------------------
    # 3. Benchmark regional weights
    # -------------------------------------------------------
    bm_regional = build_benchmark_regional_weights(regions, market_caps, rebalance_dates)
    region_map = regions.reindex(bt_returns.columns).fillna(0)

    # -------------------------------------------------------
    # 4. Compute MKT benchmark
    # -------------------------------------------------------
    print("\n  Computing MKT (cap-weighted) benchmark...")
    mkt_daily = compute_mkt_benchmark(bt_returns, bt_mcaps, rebalance_dates)
    mkt_daily.name = "MKT"

    # -------------------------------------------------------
    # 5. Run backtest for all strategies
    # -------------------------------------------------------
    print("\n  Running backtest for EW, MKT2, ERC, MV, MDP...")
    methods = ["EW", "MKT2", "ERC", "MV", "MDP"]

    bt_result = run_backtest(
        daily_returns=bt_returns,
        market_caps=bt_mcaps,
        rebalance_dates=rebalance_dates,
        methods=methods,
        region_map=region_map,
        benchmark_weights=bm_regional,
        max_weight=MAX_WEIGHT,
        region_cap=REGION_CAP,
        turnover_penalty=TURNOVER_PENALTY,
        shrinkage=0.0,
    )

    daily_port_returns = bt_result["daily_returns"]

    # -------------------------------------------------------
    # 6. Combine MKT and portfolio returns
    # -------------------------------------------------------
    all_daily = pd.concat([
        mkt_daily.rename("MKT"),
        daily_port_returns.rename(columns={"MKT2": "MKT/2"}),
    ], axis=1).sort_index()

    # Forward fill minor gaps
    all_daily = all_daily.ffill(limit=3).dropna(how="all")

    # Monthly aggregation
    all_monthly = daily_to_monthly(all_daily)

    strategy_order = ["MKT", "MKT/2", "EW", "ERC", "MV", "MDP"]
    available = [s for s in strategy_order if s in all_daily.columns]

    all_daily = all_daily[available]
    all_monthly = all_monthly[available]

    # -------------------------------------------------------
    # 7. Performance metrics
    # -------------------------------------------------------
    print("\n  Computing performance metrics...")

    # Rename turnover/DR columns
    turn_df = bt_result["turnover_history"].rename(columns={"MKT2": "MKT/2"})
    dr_df = bt_result["ex_ante_dr"].rename(columns={"MKT2": "MKT/2"})
    hold_df = bt_result["holdings_history"].rename(columns={"MKT2": "MKT/2"})
    weights_history = {k if k != "MKT2" else "MKT/2": v
                       for k, v in bt_result["weights_history"].items()}

    perf_table = compute_performance_table(
        daily_returns=all_daily,
        monthly_returns=all_monthly,
        benchmark_col="MKT",
        ex_ante_dr=dr_df,
        weights_history=weights_history,
        turnover_history=turn_df,
    )

    print("\n--- Exhibit 1 Style: Performance Summary ---")
    print(perf_table.to_string())

    # Print numeric metrics separately for easy comparison
    print("\n--- Numerical Metrics (for paper comparison) ---")
    for strat in available:
        d_ret = all_daily[strat].dropna()
        m_ret = all_monthly[strat].dropna()
        if len(d_ret) == 0:
            continue
        ann_ret = annualized_return(m_ret, "monthly")
        vol_daily = annualized_volatility(d_ret, "daily")
        sharpe_d = annualized_sharpe(d_ret, freq="daily")
        dr_val = float(dr_df[strat].mean()) if strat in dr_df.columns else np.nan
        n_hold = float(hold_df[strat].mean()) if strat in hold_df.columns else np.nan
        print(f"  {strat:6s}: Ann.Return={ann_ret:.1%}, DailyVol={vol_daily:.1%}, "
              f"Sharpe(daily)={sharpe_d:.2f}, DR={dr_val:.2f}, Holdings={n_hold:.0f}")

    # Paper targets (for reference):
    # MKT: return~3.1%, DR~2.3; EW: ~5.8%; ERC: ~6.3%, DR~3.0
    # MV: ~6.7%, vol~10%, DR~3.4; MDP: ~7.9%, vol~11.2%, DR~3.7 (highest Sharpe)
    print("\n  Paper targets (from Table 1):")
    print("  MKT: ret=3.1%, vol=15.6%, Sharpe=0.10, DR=2.3")
    print("  EW:  ret=5.8%, vol=15.5%, Sharpe=0.24, DR=2.8")
    print("  ERC: ret=6.3%, vol=12.5%, Sharpe=0.29, DR=3.0")
    print("  MV:  ret=6.7%, vol=10.0%, Sharpe=0.35, DR=3.4")
    print("  MDP: ret=7.9%, vol=11.2%, Sharpe=0.41, DR=3.7  (highest Sharpe)")

    # -------------------------------------------------------
    # 8. Generate factor series for exp_5
    # -------------------------------------------------------
    print("\n  Generating factor series for Fama-French regression...")
    factors = generate_factor_series(
        bt_returns, bt_mcaps,
        start_date="1999-01-01",
        end_date="2010-12-31",
        seed=SEED,
    )
    factors.to_parquet("data/factors_monthly.parquet")
    all_monthly.to_parquet("data/portfolio_returns_monthly.parquet")
    all_daily.to_parquet("data/portfolio_returns_daily.parquet")

    # -------------------------------------------------------
    # 9. Save results
    # -------------------------------------------------------
    perf_table.to_csv("results/exp_3_performance_table.csv")
    all_monthly.to_csv("results/exp_3_monthly_returns.csv")

    _generate_exp3_plots(all_daily, all_monthly, available, dr_df, hold_df)

    print("\nResults saved to results/exp_3_*.csv")
    return {
        "daily_returns": all_daily,
        "monthly_returns": all_monthly,
        "performance_table": perf_table,
        "ex_ante_dr": dr_df,
        "factors": factors,
    }


def _generate_exp3_plots(all_daily, all_monthly, available, dr_df, hold_df):
    """Generate Exhibit 1 and Exhibit 4 style plots."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Experiment 3: Empirical Backtest — MSCI World Proxy 1999-2010\n"
                 "(Synthetic proxy data; paper target ordering shown)", fontsize=12)

    colors = plt.cm.Set1(np.linspace(0, 0.9, len(available)))
    color_map = {s: c for s, c in zip(available, colors)}

    # Plot 1: Cumulative performance (Exhibit 4 style)
    ax = axes[0, 0]
    for strat in available:
        if strat not in all_monthly.columns:
            continue
        m_ret = all_monthly[strat].dropna()
        if len(m_ret) == 0:
            continue
        cum_ret = (1 + m_ret).cumprod()
        ax.plot(cum_ret.index, cum_ret.values, label=strat, linewidth=1.5,
                color=color_map[strat])
    ax.set_title("Cumulative Monthly Performance (Exhibit 4 Style)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return (base = 1)")
    ax.legend(fontsize=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.grid(True, alpha=0.3)

    # Plot 2: Annualized return vs volatility
    ax = axes[0, 1]
    for strat in available:
        if strat not in all_monthly.columns:
            continue
        m_ret = all_monthly[strat].dropna()
        d_ret = all_daily[strat].dropna() if strat in all_daily.columns else m_ret
        if len(m_ret) == 0:
            continue
        ann_ret = annualized_return(m_ret, "monthly")
        vol = annualized_volatility(d_ret, "daily") if len(d_ret) > 0 else 0
        ax.scatter(vol, ann_ret, label=strat, s=100, color=color_map[strat])
        ax.annotate(strat, (vol, ann_ret), fontsize=8, xytext=(5, 5),
                    textcoords="offset points")
    ax.set_title("Return vs Volatility (Risk-Return Plot)")
    ax.set_xlabel("Annualized Daily Volatility")
    ax.set_ylabel("Annualized Return")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))
    ax.grid(True, alpha=0.3)

    # Plot 3: Ex-ante DR over time
    ax = axes[1, 0]
    for strat in dr_df.columns:
        if strat not in color_map:
            continue
        dr_series = dr_df[strat].dropna()
        if len(dr_series) == 0:
            continue
        ax.plot(dr_series.index, dr_series.values, "o-", label=strat,
                color=color_map.get(strat, "gray"), linewidth=1.5, markersize=5)
    ax.set_title("Ex-Ante Diversification Ratio Over Time")
    ax.set_xlabel("Rebalance Date")
    ax.set_ylabel("DR (ex-ante)")
    ax.legend(fontsize=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(True, alpha=0.3)

    # Plot 4: Holdings over time
    ax = axes[1, 1]
    for strat in hold_df.columns:
        if strat not in color_map:
            continue
        h_series = hold_df[strat].dropna()
        if len(h_series) == 0:
            continue
        ax.plot(h_series.index, h_series.values, "o-", label=strat,
                color=color_map.get(strat, "gray"), linewidth=1.5, markersize=5)
    ax.set_title("Average Holdings (Active Weights > 1e-6)")
    ax.set_xlabel("Rebalance Date")
    ax.set_ylabel("Number of Holdings")
    ax.legend(fontsize=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/exp_3_performance_plots.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: results/exp_3_performance_plots.png")


if __name__ == "__main__":
    results = run_exp_3()
    print("\n[Experiment 3 Complete]")
