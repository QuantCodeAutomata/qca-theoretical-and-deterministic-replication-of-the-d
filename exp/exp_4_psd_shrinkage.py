"""
Experiment 4: PSD-shrinkage robustness backtest (ERCPSD, MVPSD, MDPPSD).

Applies 50% Ledoit-Wolf-style correlation shrinkage toward the identity:
  C_PSD = 0.5 * C_sample + 0.5 * I

Then rebuilds the covariance and runs ERC, MV, MDP with this matrix.
Compares results to Exhibit 2 from the paper.

Results saved to results/exp_4_*.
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
from data.data_loader import (
    generate_synthetic_global_equity,
    build_benchmark_regional_weights,
)
from exp.exp_3_empirical import compute_mkt_benchmark

import os
os.makedirs("results", exist_ok=True)

# ============================================================
# Parameters (same as exp_3)
# ============================================================

START_DATE = "1998-06-01"
END_DATE = "2010-12-31"
N_ASSETS = 200
MAX_WEIGHT = 0.015
REGION_CAP = 0.05
TURNOVER_PENALTY = 5.0
SHRINKAGE = 0.5          # 50% toward identity matrix (paper's PSD specification)
SEED = 42


def run_exp_4() -> dict:
    """Run PSD-shrinkage robustness backtest."""
    print("\n" + "=" * 70)
    print("EXPERIMENT 4: PSD-Shrinkage Robustness Backtest")
    print("=" * 70)
    print(f"Shrinkage: C_PSD = {SHRINKAGE} * C + {1-SHRINKAGE} * I")
    print("NOTE: Using same synthetic proxy data as Experiment 3.")

    # -------------------------------------------------------
    # 1. Load data (same as exp_3)
    # -------------------------------------------------------
    print("\n  Loading synthetic global equity data...")
    returns, market_caps, regions = generate_synthetic_global_equity(
        n_assets=N_ASSETS, start_date=START_DATE, end_date=END_DATE, seed=SEED,
    )
    bt_returns = returns.loc["1999-01-01":"2010-12-31"]
    bt_mcaps = market_caps.loc["1999-01-01":"2010-12-31"]

    # -------------------------------------------------------
    # 2. Rebalance schedule (same as exp_3)
    # -------------------------------------------------------
    rebalance_dates = get_rebalance_dates(1999, 2010, months=(5, 11))
    rebalance_dates = rebalance_dates[rebalance_dates <= bt_returns.index[-1]]
    print(f"  Rebalance dates: {len(rebalance_dates)}")

    # -------------------------------------------------------
    # 3. Regional constraints
    # -------------------------------------------------------
    bm_regional = build_benchmark_regional_weights(regions, market_caps, rebalance_dates)
    region_map = regions.reindex(bt_returns.columns).fillna(0)

    # -------------------------------------------------------
    # 4. MKT benchmark
    # -------------------------------------------------------
    print("\n  Computing MKT benchmark...")
    mkt_daily = compute_mkt_benchmark(bt_returns, bt_mcaps, rebalance_dates)
    mkt_daily.name = "MKT"

    # -------------------------------------------------------
    # 5. Run PSD backtest
    # -------------------------------------------------------
    print("\n  Running PSD-shrinkage backtest (ERCPSD, MVPSD, MDPPSD)...")
    methods_psd = ["ERC", "MV", "MDP"]

    bt_psd = run_backtest(
        daily_returns=bt_returns,
        market_caps=bt_mcaps,
        rebalance_dates=rebalance_dates,
        methods=methods_psd,
        region_map=region_map,
        benchmark_weights=bm_regional,
        max_weight=MAX_WEIGHT,
        region_cap=REGION_CAP,
        turnover_penalty=TURNOVER_PENALTY,
        shrinkage=SHRINKAGE,  # KEY: 50% shrinkage
    )

    daily_psd = bt_psd["daily_returns"].rename(columns={
        "ERC": "ERCPSD", "MV": "MVPSD", "MDP": "MDPPSD"
    })

    # -------------------------------------------------------
    # 6. Combine with MKT
    # -------------------------------------------------------
    all_daily = pd.concat([mkt_daily, daily_psd], axis=1).sort_index()
    all_daily = all_daily.ffill(limit=3).dropna(how="all")
    all_monthly = daily_to_monthly(all_daily)

    strategy_order = ["MKT", "ERCPSD", "MVPSD", "MDPPSD"]
    available = [s for s in strategy_order if s in all_daily.columns]
    all_daily = all_daily[available]
    all_monthly = all_monthly[available]

    # -------------------------------------------------------
    # 7. Rename backtest artifacts
    # -------------------------------------------------------
    turn_df = bt_psd["turnover_history"].rename(columns={"ERC": "ERCPSD", "MV": "MVPSD", "MDP": "MDPPSD"})
    dr_df = bt_psd["ex_ante_dr"].rename(columns={"ERC": "ERCPSD", "MV": "MVPSD", "MDP": "MDPPSD"})
    hold_df = bt_psd["holdings_history"].rename(columns={"ERC": "ERCPSD", "MV": "MVPSD", "MDP": "MDPPSD"})
    weights_history = {
        ("ERCPSD" if k == "ERC" else "MVPSD" if k == "MV" else "MDPPSD"): v
        for k, v in bt_psd["weights_history"].items()
    }

    # -------------------------------------------------------
    # 8. Performance metrics
    # -------------------------------------------------------
    print("\n  Computing performance metrics...")
    perf_table = compute_performance_table(
        daily_returns=all_daily,
        monthly_returns=all_monthly,
        benchmark_col="MKT",
        ex_ante_dr=dr_df,
        weights_history=weights_history,
        turnover_history=turn_df,
    )

    print("\n--- Exhibit 2 Style: PSD Robustness Performance Summary ---")
    print(perf_table.to_string())

    print("\n--- Numerical Metrics (for paper comparison) ---")
    for strat in available:
        d_ret = all_daily[strat].dropna()
        m_ret = all_monthly[strat].dropna()
        if len(m_ret) == 0:
            continue
        ann_ret = annualized_return(m_ret, "monthly")
        vol_daily = annualized_volatility(d_ret, "daily")
        sharpe_d = annualized_sharpe(d_ret, freq="daily")
        dr_val = float(dr_df[strat].mean()) if strat in dr_df.columns else np.nan
        n_hold = float(hold_df[strat].mean()) if strat in hold_df.columns else np.nan
        to_val = float(turn_df[strat].mean() * 2) if strat in turn_df.columns else np.nan
        print(f"  {strat:8s}: Ann.Return={ann_ret:.1%}, DailyVol={vol_daily:.1%}, "
              f"Sharpe(daily)={sharpe_d:.2f}, DR={dr_val:.2f}, "
              f"Holdings={n_hold:.0f}, Turnover={to_val:.0%}")

    print("\n  Paper targets (Exhibit 2):")
    print("  ERCPSD: ret=6.2%, vol=13.2%, TO=45%, DR=2.9, holdings=793, Sharpe=0.24")
    print("  MVPSD:  ret=6.7%, vol=10.2%, TO=66%, DR=3.2, holdings=200, Sharpe=0.35")
    print("  MDPPSD: ret=7.8%, vol=11.3%, TO=76%, DR=3.6, holdings=161, Sharpe=0.41")

    # -------------------------------------------------------
    # 9. Sensitivity analysis: vary shrinkage
    # -------------------------------------------------------
    print("\n  Running shrinkage sensitivity analysis (25%, 50%, 75%)...")
    sensitivity_results = {}

    for shrink_level in [0.25, 0.50, 0.75]:
        bt_sens = run_backtest(
            daily_returns=bt_returns,
            market_caps=bt_mcaps,
            rebalance_dates=rebalance_dates,
            methods=["MDP"],
            region_map=region_map,
            benchmark_weights=bm_regional,
            max_weight=MAX_WEIGHT,
            region_cap=REGION_CAP,
            turnover_penalty=TURNOVER_PENALTY,
            shrinkage=shrink_level,
        )
        d_ret = bt_sens["daily_returns"]["MDP"].dropna()
        dr_s = bt_sens["ex_ante_dr"]["MDP"].mean()
        m_ret = daily_to_monthly(bt_sens["daily_returns"])["MDP"].dropna()
        sensitivity_results[shrink_level] = {
            "shrinkage": shrink_level,
            "ann_return": annualized_return(m_ret, "monthly"),
            "vol_daily": annualized_volatility(d_ret, "daily"),
            "sharpe": annualized_sharpe(d_ret, freq="daily"),
            "dr_mean": float(dr_s),
            "holdings_mean": float(bt_sens["holdings_history"]["MDP"].mean()),
        }

    sens_df = pd.DataFrame(sensitivity_results).T
    print("\nMDP Sensitivity to Shrinkage Intensity:")
    print(sens_df.to_string())

    # -------------------------------------------------------
    # 10. Save results
    # -------------------------------------------------------
    perf_table.to_csv("results/exp_4_performance_table.csv")
    all_monthly.to_csv("results/exp_4_monthly_returns.csv")
    sens_df.to_csv("results/exp_4_shrinkage_sensitivity.csv")

    _generate_exp4_plots(all_daily, all_monthly, available, dr_df, hold_df, sens_df)

    print("\nResults saved to results/exp_4_*.csv")
    return {
        "daily_returns": all_daily,
        "monthly_returns": all_monthly,
        "performance_table": perf_table,
        "shrinkage_sensitivity": sens_df,
    }


def _generate_exp4_plots(all_daily, all_monthly, available, dr_df, hold_df, sens_df):
    """Generate plots for Experiment 4."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Experiment 4: PSD-Shrinkage Robustness (50% toward Identity)\n"
                 "(Synthetic proxy data)", fontsize=12)

    colors_map = {
        "MKT": "gray", "ERCPSD": "royalblue", "MVPSD": "forestgreen", "MDPPSD": "crimson"
    }

    # Plot 1: Cumulative returns
    ax = axes[0, 0]
    for strat in available:
        m_ret = all_monthly[strat].dropna()
        if len(m_ret) == 0:
            continue
        cum = (1 + m_ret).cumprod()
        ax.plot(cum.index, cum.values, label=strat, linewidth=2,
                color=colors_map.get(strat, "black"))
    ax.set_title("Cumulative Performance (PSD Portfolios)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return")
    ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(True, alpha=0.3)

    # Plot 2: Return-vol scatter
    ax = axes[0, 1]
    for strat in available:
        m_ret = all_monthly[strat].dropna()
        d_ret = all_daily[strat].dropna() if strat in all_daily.columns else m_ret
        if len(m_ret) == 0:
            continue
        ann_r = annualized_return(m_ret, "monthly")
        vol = annualized_volatility(d_ret, "daily")
        ax.scatter(vol, ann_r, s=120, color=colors_map.get(strat, "black"), label=strat, zorder=5)
        ax.annotate(strat, (vol, ann_r), fontsize=9, xytext=(6, 6), textcoords="offset points")
    ax.set_title("Risk-Return Plot (PSD Portfolios)")
    ax.set_xlabel("Annualized Daily Volatility")
    ax.set_ylabel("Annualized Return")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))
    ax.grid(True, alpha=0.3)

    # Plot 3: Ex-ante DR comparison
    ax = axes[1, 0]
    for strat in dr_df.columns:
        dr_series = dr_df[strat].dropna()
        if len(dr_series) == 0:
            continue
        ax.plot(dr_series.index, dr_series.values, "o-", label=strat,
                color=colors_map.get(strat, "gray"), linewidth=1.5, markersize=5)
    ax.set_title("Ex-Ante Diversification Ratio (PSD)")
    ax.set_xlabel("Rebalance Date")
    ax.set_ylabel("DR")
    ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(True, alpha=0.3)

    # Plot 4: Shrinkage sensitivity for MDP
    ax = axes[1, 1]
    if len(sens_df) > 0:
        shrink_levels = [float(s) for s in sens_df.index]
        drs = [float(sens_df.loc[s, "dr_mean"]) for s in sens_df.index]
        sharpes = [float(sens_df.loc[s, "sharpe"]) for s in sens_df.index]
        ax2 = ax.twinx()
        ax.plot(shrink_levels, drs, "b-o", label="DR (left)", linewidth=2)
        ax2.plot(shrink_levels, sharpes, "r-s", label="Sharpe (right)", linewidth=2)
        ax.set_title("MDP: DR and Sharpe vs Shrinkage Intensity")
        ax.set_xlabel("Shrinkage Intensity (toward identity)")
        ax.set_ylabel("Ex-Ante DR", color="blue")
        ax2.set_ylabel("Sharpe Ratio", color="red")
        ax.tick_params(axis="y", labelcolor="blue")
        ax2.tick_params(axis="y", labelcolor="red")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/exp_4_psd_plots.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: results/exp_4_psd_plots.png")


if __name__ == "__main__":
    results = run_exp_4()
    print("\n[Experiment 4 Complete]")
