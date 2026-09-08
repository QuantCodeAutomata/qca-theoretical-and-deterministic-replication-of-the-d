"""
Fama-French three-factor regression analysis.

Using statsmodels OLS — Context7 confirmed.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from typing import Optional


def run_ff3_regression(
    portfolio_excess_returns: pd.Series,
    factors: pd.DataFrame,
    portfolio_name: str = "Portfolio",
    robust_se: bool = False,
) -> dict:
    """
    Estimate OLS Fama-French three-factor regression:

        R_p,t - R_f,t = alpha + beta_MKT * MKT_t + beta_SMB * SMB_t
                         + beta_HML * HML_t + epsilon_t

    Parameters
    ----------
    portfolio_excess_returns : Monthly excess return series (already R_p - R_f).
    factors                  : DataFrame with columns ['MKT', 'SMB', 'HML'].
    portfolio_name           : Name label for the portfolio.
    robust_se                : If True, also compute HC1 robust standard errors.

    Returns
    -------
    dict with regression results (coefficients, t-stats, p-values, R^2, alpha).
    """
    # Align dates
    aligned = pd.concat([portfolio_excess_returns, factors], axis=1, join="inner").dropna()
    if len(aligned) < 10:
        raise ValueError(f"Insufficient data for regression: {len(aligned)} observations.")

    y = aligned.iloc[:, 0]
    X = sm.add_constant(aligned[["MKT", "SMB", "HML"]])

    model = sm.OLS(y, X)
    results = model.fit()

    # Monthly alpha -> annualized
    alpha_monthly = results.params["const"]
    alpha_annual = (1 + alpha_monthly) ** 12 - 1

    output = {
        "portfolio": portfolio_name,
        "n_obs": int(results.nobs),
        "alpha_monthly": float(alpha_monthly),
        "alpha_annual": float(alpha_annual),
        "beta_MKT": float(results.params["MKT"]),
        "beta_SMB": float(results.params["SMB"]),
        "beta_HML": float(results.params["HML"]),
        "t_alpha": float(results.tvalues["const"]),
        "t_MKT": float(results.tvalues["MKT"]),
        "t_SMB": float(results.tvalues["SMB"]),
        "t_HML": float(results.tvalues["HML"]),
        "r_squared": float(results.rsquared),
        "adj_r_squared": float(results.rsquared_adj),
        "aic": float(results.aic),
        "bic": float(results.bic),
    }

    if robust_se:
        robust_results = results.get_robustcov_results(cov_type="HC1")
        # tvalues may be a numpy array in some statsmodels versions; wrap with param index
        robust_tv = pd.Series(np.asarray(robust_results.tvalues), index=results.params.index)
        output["robust_t_alpha"] = float(robust_tv["const"])
        output["robust_t_MKT"] = float(robust_tv["MKT"])
        output["robust_t_SMB"] = float(robust_tv["SMB"])
        output["robust_t_HML"] = float(robust_tv["HML"])

    return output


def run_ff3_all_portfolios(
    monthly_returns: pd.DataFrame,
    rf_monthly: pd.Series,
    mkt_monthly: pd.Series,
    smb_monthly: pd.Series,
    hml_monthly: pd.Series,
    robust_se: bool = True,
) -> pd.DataFrame:
    """
    Run Fama-French three-factor regression for all portfolio strategies.

    Parameters
    ----------
    monthly_returns : (T, S) DataFrame of monthly portfolio returns.
    rf_monthly      : Monthly risk-free rate.
    mkt_monthly     : Monthly MKT factor (MSCI World excess return).
    smb_monthly     : Monthly SMB factor (small-minus-big).
    hml_monthly     : Monthly HML factor (value-minus-growth).
    robust_se       : Include HC1 robust standard errors.

    Returns
    -------
    pd.DataFrame with one row per strategy.
    """
    factors = pd.DataFrame({
        "MKT": mkt_monthly,
        "SMB": smb_monthly,
        "HML": hml_monthly,
    })

    results = []
    for col in monthly_returns.columns:
        # Compute excess returns
        aligned_rf = rf_monthly.reindex(monthly_returns.index).fillna(0)
        excess = monthly_returns[col] - aligned_rf
        try:
            res = run_ff3_regression(excess, factors, portfolio_name=col, robust_se=robust_se)
            results.append(res)
        except Exception as e:
            print(f"Regression failed for {col}: {e}")

    if not results:
        return pd.DataFrame()

    df = pd.DataFrame(results).set_index("portfolio")
    return df


# ---------------------------------------------------------------------------
# Public aliases and utility functions expected by tests and exp scripts
# ---------------------------------------------------------------------------

def run_factor_regression(
    portfolio_excess_returns: pd.Series,
    factors: pd.DataFrame,
) -> dict:
    """
    Public alias for run_ff3_regression with standardized return format.

    Parameters
    ----------
    portfolio_excess_returns : Monthly excess return series.
    factors                  : DataFrame with columns ['MKT', 'SMB', 'HML'].

    Returns
    -------
    dict with keys: alpha, alpha_annualized, betas, t_stats, r_squared, residuals.
    """
    aligned = pd.concat([portfolio_excess_returns, factors], axis=1, join="inner").dropna()
    if len(aligned) < 5:
        raise ValueError(f"Insufficient data: {len(aligned)} observations.")

    y = aligned.iloc[:, 0]
    X = sm.add_constant(aligned[["MKT", "SMB", "HML"]])
    model = sm.OLS(y, X)
    results = model.fit()

    alpha_monthly = float(results.params["const"])
    alpha_annual = float((1 + alpha_monthly) ** 12 - 1)

    return {
        "alpha": alpha_monthly,
        "alpha_annualized": alpha_annual,
        "betas": {
            "MKT": float(results.params["MKT"]),
            "SMB": float(results.params["SMB"]),
            "HML": float(results.params["HML"]),
        },
        "t_stats": {
            "const": float(results.tvalues["const"]),
            "MKT": float(results.tvalues["MKT"]),
            "SMB": float(results.tvalues["SMB"]),
            "HML": float(results.tvalues["HML"]),
        },
        "r_squared": float(results.rsquared),
        "residuals": pd.Series(results.resid.values, index=y.index),
        "n_obs": int(results.nobs),
    }


def annualize_monthly_alpha(monthly_alpha: float) -> float:
    """
    Annualize monthly alpha via compounding: (1 + alpha_monthly)^12 - 1.

    Parameters
    ----------
    monthly_alpha : Monthly alpha as a decimal (e.g. 0.002 = 0.2%).

    Returns
    -------
    float Annualized alpha.
    """
    return (1 + monthly_alpha) ** 12 - 1


def construct_smb_proxy(small_cap: pd.Series, large_cap: pd.Series) -> pd.Series:
    """
    Construct SMB (Small-Minus-Big) factor as small_cap - large_cap.

    Parameters
    ----------
    small_cap : Return series for small-cap basket.
    large_cap : Return series for large-cap basket.

    Returns
    -------
    pd.Series SMB factor.
    """
    aligned = small_cap.align(large_cap, join="inner")[0]
    large_aligned = small_cap.align(large_cap, join="inner")[1]
    smb = aligned - large_aligned
    smb.name = "SMB"
    return smb


def construct_hml_proxy(value: pd.Series, growth: pd.Series) -> pd.Series:
    """
    Construct HML (High-Minus-Low) factor as value - growth.

    Parameters
    ----------
    value  : Return series for value basket.
    growth : Return series for growth basket.

    Returns
    -------
    pd.Series HML factor.
    """
    aligned_val, aligned_gro = value.align(growth, join="inner")
    hml = aligned_val - aligned_gro
    hml.name = "HML"
    return hml


def align_monthly_series(s1: pd.Series, s2: pd.Series):
    """
    Align two monthly series to their intersection of dates.

    Parameters
    ----------
    s1 : First series.
    s2 : Second series.

    Returns
    -------
    Tuple (s1_aligned, s2_aligned) on common date index.
    """
    common = s1.index.intersection(s2.index)
    return s1.loc[common], s2.loc[common]


def make_summary_table(
    portfolios: dict,
    factors: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build Exhibit-3-style Fama-French regression summary table.

    Parameters
    ----------
    portfolios : Dict of {name: excess_return_series}.
    factors    : DataFrame with columns ['MKT', 'SMB', 'HML'].

    Returns
    -------
    pd.DataFrame with one row per portfolio.
    """
    rows = []
    for name, excess_ret in portfolios.items():
        try:
            res = run_factor_regression(excess_ret, factors)
            rows.append({
                "strategy": name,
                "alpha_monthly": res["alpha"],
                "alpha_annualized": res["alpha_annualized"],
                "beta_MKT": res["betas"]["MKT"],
                "beta_SMB": res["betas"]["SMB"],
                "beta_HML": res["betas"]["HML"],
                "t_alpha": res["t_stats"]["const"],
                "t_MKT": res["t_stats"]["MKT"],
                "t_SMB": res["t_stats"]["SMB"],
                "t_HML": res["t_stats"]["HML"],
                "R_squared": res["r_squared"],
                "n_obs": res["n_obs"],
            })
        except Exception as e:
            print(f"Regression failed for {name}: {e}")

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index("strategy")


def format_ff3_exhibit(results_df: pd.DataFrame) -> pd.DataFrame:
    """
    Format regression results as an Exhibit 3-style table.

    Parameters
    ----------
    results_df : Output of run_ff3_all_portfolios.

    Returns
    -------
    pd.DataFrame formatted for display.
    """
    display_cols = {
        "alpha_annual": "Alpha (ann.)",
        "t_alpha": "t(Alpha)",
        "beta_MKT": "Beta MKT",
        "t_MKT": "t(MKT)",
        "beta_SMB": "Beta SMB",
        "t_SMB": "t(SMB)",
        "beta_HML": "Beta HML",
        "t_HML": "t(HML)",
        "r_squared": "R²",
        "n_obs": "N Obs",
    }
    out = results_df[[c for c in display_cols if c in results_df.columns]].copy()
    out.columns = [display_cols[c] for c in out.columns]

    # Format percentages and decimals
    if "Alpha (ann.)" in out.columns:
        out["Alpha (ann.)"] = out["Alpha (ann.)"].apply(lambda x: f"{x:.2%}")
    for c in ["Beta MKT", "Beta SMB", "Beta HML"]:
        if c in out.columns:
            out[c] = out[c].apply(lambda x: f"{x:.2f}")
    for c in ["t(Alpha)", "t(MKT)", "t(SMB)", "t(HML)"]:
        if c in out.columns:
            out[c] = out[c].apply(lambda x: f"{x:.2f}")
    if "R²" in out.columns:
        out["R²"] = out["R²"].apply(lambda x: f"{x:.1%}")
    return out
