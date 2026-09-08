"""
Experiment 5: Fama-French three-factor regression for EW, ERC, MV, MDP.

Estimates:
  R_p,t - R_f,t = alpha + beta_MKT * MKT_t + beta_SMB * SMB_t
                  + beta_HML * HML_t + epsilon_t

Uses monthly portfolio returns from exp_3 and synthetic factor series.

Results saved to results/exp_5_*.
"""

import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm

sys.path.insert(0, "/workspace/project")

from src.factor_model import (
    run_ff3_all_portfolios,
    format_ff3_exhibit,
)

os.makedirs("results", exist_ok=True)

# ============================================================
# Load data
# ============================================================

def load_experiment_data() -> tuple:
    """
    Load monthly portfolio returns and factor series from exp_3 outputs.
    Falls back to synthetic generation if files don't exist.

    Returns
    -------
    (monthly_returns, factors) DataFrames.
    """
    returns_path = "data/portfolio_returns_monthly.parquet"
    factors_path = "data/factors_monthly.parquet"

    if os.path.exists(returns_path) and os.path.exists(factors_path):
        print("  Loading from exp_3 output files...")
        monthly_returns = pd.read_parquet(returns_path)
        factors = pd.read_parquet(factors_path)
    else:
        print("  exp_3 data not found; generating from scratch...")
        from exp.exp_3_empirical import run_exp_3
        exp3_results = run_exp_3()
        monthly_returns = exp3_results["monthly_returns"]
        factors = exp3_results["factors"]

    return monthly_returns, factors


# ============================================================
# Main runner
# ============================================================

def run_exp_5() -> dict:
    """Run Fama-French three-factor regression and report results."""
    print("\n" + "=" * 70)
    print("EXPERIMENT 5: Fama-French Three-Factor Regression")
    print("=" * 70)

    # -------------------------------------------------------
    # 1. Load data
    # -------------------------------------------------------
    monthly_returns, factors = load_experiment_data()
    print(f"\n  Portfolio returns: {monthly_returns.shape[0]} months, "
          f"{monthly_returns.shape[1]} strategies")
    print(f"  Factors: {factors.shape[0]} months, columns={list(factors.columns)}")

    # -------------------------------------------------------
    # 2. Align data
    # -------------------------------------------------------
    common_idx = monthly_returns.index.intersection(factors.index)
    if len(common_idx) < 12:
        print(f"  WARNING: Only {len(common_idx)} common months. Check data alignment.")
    print(f"  Aligned sample: {len(common_idx)} months "
          f"({common_idx[0].date() if len(common_idx) > 0 else 'N/A'} to "
          f"{common_idx[-1].date() if len(common_idx) > 0 else 'N/A'})")

    monthly_aligned = monthly_returns.loc[common_idx]
    factors_aligned = factors.loc[common_idx]

    # Strategies to analyze (from exp_3)
    strategies = [s for s in ["EW", "ERC", "MV", "MDP"] if s in monthly_aligned.columns]
    if not strategies:
        print("  WARNING: No expected strategies found. Available:", monthly_aligned.columns.tolist())
        strategies = monthly_aligned.columns.tolist()[:5]

    monthly_strats = monthly_aligned[strategies]

    # -------------------------------------------------------
    # 3. Run Fama-French regressions
    # -------------------------------------------------------
    print(f"\n  Running FF3 regressions for: {strategies}")
    rf_monthly = factors_aligned["RF"]
    mkt_monthly = factors_aligned["MKT"]
    smb_monthly = factors_aligned["SMB"]
    hml_monthly = factors_aligned["HML"]

    results_df = run_ff3_all_portfolios(
        monthly_returns=monthly_strats,
        rf_monthly=rf_monthly,
        mkt_monthly=mkt_monthly,
        smb_monthly=smb_monthly,
        hml_monthly=hml_monthly,
        robust_se=True,
    )

    # -------------------------------------------------------
    # 4. Display results
    # -------------------------------------------------------
    print("\n--- Exhibit 3 Style: Factor Regression Results ---")
    if not results_df.empty:
        exhibit_df = format_ff3_exhibit(results_df)
        print(exhibit_df.to_string())
    else:
        print("  No regression results produced.")
        exhibit_df = pd.DataFrame()

    # -------------------------------------------------------
    # 5. Compare to paper targets
    # -------------------------------------------------------
    print("\n--- Comparison to Paper (Exhibit 3) ---")
    paper_targets = {
        "EW":  {"beta_MKT": 0.96, "beta_SMB": 0.41, "beta_HML": 0.06,
                "alpha_annual": 0.0004, "r_squared": 0.99},
        "ERC": {"beta_MKT": 0.71, "beta_SMB": 0.41, "beta_HML": 0.14,
                "alpha_annual": 0.0014, "r_squared": 0.93},
        "MV":  {"beta_MKT": 0.46, "beta_SMB": 0.23, "beta_HML": 0.23,
                "alpha_annual": 0.0135, "r_squared": 0.70},
        "MDP": {"beta_MKT": 0.57, "beta_SMB": 0.31, "beta_HML": 0.16,
                "alpha_annual": 0.0226, "r_squared": 0.80},
    }

    if not results_df.empty:
        comp_rows = []
        for strat in strategies:
            if strat not in results_df.index:
                continue
            if strat not in paper_targets:
                continue
            res = results_df.loc[strat]
            tgt = paper_targets[strat]
            row = {
                "Strategy": strat,
                "Computed beta_MKT": round(res["beta_MKT"], 2),
                "Paper beta_MKT": tgt["beta_MKT"],
                "Computed beta_SMB": round(res["beta_SMB"], 2),
                "Paper beta_SMB": tgt["beta_SMB"],
                "Computed beta_HML": round(res["beta_HML"], 2),
                "Paper beta_HML": tgt["beta_HML"],
                "Computed R²": round(res["r_squared"], 2),
                "Paper R²": tgt["r_squared"],
            }
            comp_rows.append(row)
        if comp_rows:
            comp_df = pd.DataFrame(comp_rows).set_index("Strategy")
            print(comp_df.to_string())

    # -------------------------------------------------------
    # 6. Qualitative checks
    # -------------------------------------------------------
    print("\n--- Qualitative Verification ---")
    if not results_df.empty and len(results_df) >= 2:
        # Check: all strategies have positive SMB exposure
        smb_positive = (results_df["beta_SMB"] > 0).all()
        print(f"  All strategies have positive SMB: {smb_positive}")

        # Check: MDP has highest alpha
        if "MDP" in results_df.index:
            mdp_alpha = results_df.loc["MDP", "alpha_annual"]
            other_alphas = results_df.drop("MDP", errors="ignore")["alpha_annual"]
            mdp_highest_alpha = (mdp_alpha >= other_alphas).all()
            print(f"  MDP has highest alpha (annual): "
                  f"{mdp_alpha:.2%} -> {mdp_highest_alpha}")

        # Check: MV has highest HML (value tilt)
        if "MV" in results_df.index:
            mv_hml = results_df.loc["MV", "beta_HML"]
            other_hmls = results_df.drop("MV", errors="ignore")["beta_HML"]
            mv_highest_hml = (mv_hml >= other_hmls).all()
            print(f"  MV has highest HML loading: {mv_hml:.2f} -> {mv_highest_hml}")

        # Check: MDP has lower R² than EW
        if "MDP" in results_df.index and "EW" in results_df.index:
            mdp_r2 = results_df.loc["MDP", "r_squared"]
            ew_r2 = results_df.loc["EW", "r_squared"]
            print(f"  MDP R²={mdp_r2:.2f} < EW R²={ew_r2:.2f}: {mdp_r2 < ew_r2}")

        # Check: MKT beta ordering (EW highest, MV/MDP lower)
        betas_sorted = results_df["beta_MKT"].sort_values(ascending=False)
        print(f"  beta_MKT ranking (descending): {list(betas_sorted.index)}")

    # -------------------------------------------------------
    # 7. Save results
    # -------------------------------------------------------
    if not results_df.empty:
        results_df.to_csv("results/exp_5_ff3_regression.csv")
    if not exhibit_df.empty:
        exhibit_df.to_csv("results/exp_5_exhibit3_table.csv")

    _generate_exp5_plots(results_df, monthly_strats, factors_aligned)

    print("\nResults saved to results/exp_5_*.csv")
    return {
        "regression_results": results_df,
        "exhibit": exhibit_df,
        "monthly_returns": monthly_strats,
        "factors": factors_aligned,
    }


def _generate_exp5_plots(results_df: pd.DataFrame, monthly_returns: pd.DataFrame,
                          factors: pd.DataFrame):
    """Generate visualization plots for Experiment 5."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Experiment 5: Fama-French Three-Factor Regression", fontsize=13)

    strategies = list(results_df.index) if not results_df.empty else []
    colors_map = {
        "EW": "#e74c3c", "ERC": "#3498db", "MV": "#2ecc71",
        "MDP": "#9b59b6", "MKT": "gray", "MKT/2": "darkgray",
    }

    if results_df.empty:
        for ax in axes.flat:
            ax.text(0.5, 0.5, "No regression results", ha="center", va="center",
                    transform=ax.transAxes)
        plt.savefig("results/exp_5_ff3_plots.png", dpi=150, bbox_inches="tight")
        plt.close()
        return

    # Plot 1: Factor betas comparison
    ax = axes[0, 0]
    x = np.arange(len(strategies))
    width = 0.25
    for i, factor in enumerate(["beta_MKT", "beta_SMB", "beta_HML"]):
        vals = [results_df.loc[s, factor] if s in results_df.index else 0 for s in strategies]
        ax.bar(x + i * width, vals, width, label=factor.replace("beta_", "β_"),
               alpha=0.8)
    ax.set_xticks(x + width)
    ax.set_xticklabels(strategies)
    ax.set_title("Factor Loadings by Strategy")
    ax.set_ylabel("Beta Coefficient")
    ax.legend()
    ax.axhline(0, color="black", linewidth=0.8)
    ax.grid(True, alpha=0.3, axis="y")

    # Plot 2: Alpha comparison
    ax = axes[0, 1]
    alphas = [results_df.loc[s, "alpha_annual"] if s in results_df.index else 0 for s in strategies]
    t_alphas = [results_df.loc[s, "t_alpha"] if s in results_df.index else 0 for s in strategies]
    bar_colors = [colors_map.get(s, "steelblue") for s in strategies]
    bars = ax.bar(strategies, [a * 100 for a in alphas], color=bar_colors, alpha=0.8)
    # Add significance markers
    for j, (bar, t) in enumerate(zip(bars, t_alphas)):
        marker = "***" if abs(t) > 3 else "**" if abs(t) > 2 else "*" if abs(t) > 1.65 else ""
        if marker:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                    marker, ha="center", va="bottom", fontsize=10)
    ax.set_title("Annualized Alpha by Strategy (%)")
    ax.set_ylabel("Alpha (%/year)")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.grid(True, alpha=0.3, axis="y")

    # Plot 3: R-squared comparison
    ax = axes[1, 0]
    r2_vals = [results_df.loc[s, "r_squared"] * 100 if s in results_df.index else 0 for s in strategies]
    ax.bar(strategies, r2_vals, color=bar_colors, alpha=0.8)
    ax.set_title("R-Squared by Strategy")
    ax.set_ylabel("R² (%)")
    ax.set_ylim(0, 105)
    ax.axhline(80, color="gray", linestyle="--", alpha=0.5, label="80%")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    # Plot 4: Residual plot for MDP
    ax = axes[1, 1]
    if "MDP" in strategies and len(monthly_returns) > 0:
        mdp_excess = (monthly_returns["MDP"] - factors["RF"]).dropna()
        X = sm.add_constant(factors[["MKT", "SMB", "HML"]])
        aligned = pd.concat([mdp_excess, X], axis=1).dropna()
        if len(aligned) > 5:
            y = aligned.iloc[:, 0]
            X_aligned = aligned.iloc[:, 1:]
            model = sm.OLS(y, X_aligned).fit()
            residuals = model.resid
            ax.plot(residuals.index, residuals.values, color="purple", linewidth=1, alpha=0.7)
            ax.axhline(0, color="black", linewidth=0.8)
            ax.fill_between(residuals.index, residuals.values, 0,
                            alpha=0.2, color="purple")
            ax.set_title("MDP Regression Residuals (Monthly)")
            ax.set_xlabel("Date")
            ax.set_ylabel("Residual")
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, "Insufficient MDP data", ha="center", va="center",
                    transform=ax.transAxes)
    else:
        ax.text(0.5, 0.5, "MDP not in results", ha="center", va="center",
                transform=ax.transAxes)

    plt.tight_layout()
    plt.savefig("results/exp_5_ff3_plots.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: results/exp_5_ff3_plots.png")


if __name__ == "__main__":
    results = run_exp_5()
    print("\n[Experiment 5 Complete]")
