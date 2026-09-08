"""
Experiment 2: Synthetic invariance replication for EW, ERC, MV, MDP.

Reproduces the paper's two-asset examples:
  - Base universe {A, B}
  - Duplication universe {A, A, B}
  - Leverage universe {LA, B}
  - Polico universe {A, B, Polico}

Expected invariance compliance:
  MDP: passes all three invariances
  MV:  passes duplication only
  ERC: passes leverage only
  EW:  passes none

Results saved to results/exp_2_*.
"""

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

sys.path.insert(0, "/workspace/project")

from src.covariance import make_covariance
from src.optimizers import ew_weights, mv_qp, mdp_qp, erc_optimizer
from src.diversification import risk_contributions, diversification_ratio
from src.invariance import (
    solve_all_portfolios,
    build_duplication_universe,
    build_leverage_universe,
    build_polico_universe,
    map_duplication_exposures,
    map_leverage_exposures,
    map_polico_exposures,
    check_invariance,
    build_invariance_table,
)

import os
os.makedirs("results", exist_ok=True)

# ============================================================
# Paper parameters (exact)
# ============================================================

SIGMA_A = 0.20
SIGMA_B = 0.10
RHO_AB = 0.50
LEVERAGE = 0.25
POLICO_WEIGHTS = (0.5, 0.25, 0.25)

# ============================================================
# Step 1: Base universe {A, B}
# ============================================================

def solve_base_universe() -> dict:
    """Solve EW, ERC, MV, MDP in the base {A,B} universe."""
    sigma = np.array([SIGMA_A, SIGMA_B])
    C = np.array([[1.0, RHO_AB], [RHO_AB, 1.0]])
    Sigma = make_covariance(sigma, C)
    names = ["A", "B"]

    print("\n--- Base Universe {A, B} ---")
    print(f"sigma_A={SIGMA_A:.0%}, sigma_B={SIGMA_B:.0%}, rho_AB={RHO_AB:.0%}")
    print(f"Sigma:\n{Sigma}")

    portfolios = solve_all_portfolios(sigma, C, names)

    print("\nBase Universe Results:")
    for method, stats in portfolios.items():
        w = stats["weights"]
        rc = stats["rc"]
        dr = stats["dr"]
        print(f"  {method}: w=[{w['A']:.1%},{w['B']:.1%}], "
              f"RC=[{rc['A']:.1%},{rc['B']:.1%}], DR={dr:.4f}")

    # Expected targets from paper:
    # EW: (50%, 50%), RC~(71%, 29%)
    # ERC: ~(33%, 67%), RC=(50%, 50%)
    # MV: ~(0%, 100%)
    # MDP: ~(33%, 67%)
    return {
        "sigma": sigma,
        "C": C,
        "Sigma": Sigma,
        "portfolios": portfolios,
        "names": names,
    }


# ============================================================
# Step 2: Duplication invariance test
# ============================================================

def test_duplication_invariance(base: dict) -> pd.DataFrame:
    """
    Test invariance in {A1, A2, B} universe.

    Map back: exposure_A = w_A1 + w_A2, exposure_B = w_B.
    Expected: MV and MDP invariant, EW and ERC not.
    """
    print("\n--- Duplication Universe {A1, A2, B} ---")
    dup = build_duplication_universe(SIGMA_A, SIGMA_B, RHO_AB)
    print(f"sigma={dup['sigma']}, rho structure: A1-A2=1.0, A1-B=A2-B={RHO_AB}")

    # The {A1,A2,B} covariance is singular (A1 and A2 are identical).
    # Add tiny ridge for numerical stability, as documented.
    Sigma_dup = dup["Sigma"] + 1e-8 * np.eye(3)
    sigma_dup = dup["sigma"]
    C_dup = dup["C"]

    # Re-derive C from regularized Sigma
    d = np.sqrt(np.diag(Sigma_dup))
    C_dup_reg = Sigma_dup / np.outer(d, d)
    np.fill_diagonal(C_dup_reg, 1.0)

    dup_portfolios = solve_all_portfolios(sigma_dup, C_dup_reg, dup["names"])

    print("\nDuplication Universe Results:")
    for method, stats in dup_portfolios.items():
        w = stats["weights"]
        rc = stats["rc"]
        mapped = map_duplication_exposures(w)
        print(f"  {method}: w={dict(w.round(3))}, RC={dict(rc.round(3))}, "
              f"Mapped A={mapped['A']:.1%}, B={mapped['B']:.1%}")

    # Base exposures for comparison
    base_exposures = {}
    for method, stats in base["portfolios"].items():
        bw = stats["weights"]
        base_exposures[method] = {"A": float(bw.get("A", 0)), "B": float(bw.get("B", 0))}

    table = build_invariance_table(
        base["portfolios"], dup_portfolios,
        map_duplication_exposures,
        tol=0.02,
    )
    print("\nDuplication Invariance Table:")
    print(table.to_string())

    # Expected mapped values from paper (rounded):
    # EW: A=67%, B=33% (changed from base 50/50) => NOT invariant
    # ERC: A=46%, B=54% (changed from base 33/67) => NOT invariant
    # MV: A=0%, B=100% (same as base) => INVARIANT
    # MDP: A=33%, B=67% (same as base) => INVARIANT
    return table


# ============================================================
# Step 3: Leverage invariance test
# ============================================================

def test_leverage_invariance(base: dict) -> pd.DataFrame:
    """
    Test invariance in {LA, B} universe.

    LA = 0.25*A + 0.75*cash, so sigma_LA=5%, corr(LA,B)=rho_AB=50%.
    Map back: exposure_A = 0.25*w_LA, B = w_B, cash = 0.75*w_LA.
    Expected: ERC and MDP invariant, EW and MV not.
    """
    print("\n--- Leverage Universe {LA, B} ---")
    lev = build_leverage_universe(SIGMA_A, SIGMA_B, RHO_AB, leverage=LEVERAGE)
    print(f"sigma_LA={lev['sigma'][0]:.2%}, sigma_B={lev['sigma'][1]:.2%}, "
          f"rho(LA,B)={lev['C'][0,1]:.2%}")

    lev_portfolios = solve_all_portfolios(lev["sigma"], lev["C"], lev["names"])

    print("\nLeverage Universe Results:")
    for method, stats in lev_portfolios.items():
        w = stats["weights"]
        rc = stats["rc"]
        mapped = map_leverage_exposures(w, leverage=LEVERAGE)
        print(f"  {method}: w={dict(w.round(3))}, RC={dict(rc.round(3))}, "
              f"Mapped A={mapped['A']:.1%}, B={mapped['B']:.1%}, "
              f"cash={mapped['cash']:.1%}")

    # The paper compares risky-only normalised proportions (A/(A+B), B/(A+B))
    # rather than raw capital allocations, because LA embeds cash and the
    # invariance property is about the relative risky exposure, not the
    # fraction of total capital.  normalize_risky=True strips cash and
    # renormalises A+B → 1 before comparing with the base-universe weights.
    table = build_invariance_table(
        base["portfolios"], lev_portfolios,
        map_leverage_exposures,
        map_kwargs={"leverage": LEVERAGE},
        tol=0.02,
        normalize_risky=True,
    )
    print("\nLeverage Invariance Table (risky-only proportions compared):")
    print(table.to_string())

    # Expected from paper:
    # EW:  {LA,B} EW gives (50%,50%) -> risky A=20%, B=80% => NOT same as base A=50%,B=50%
    # ERC: -> risky A=33%, B=67% => INVARIANT (same as base)
    # MV:  -> allocates all to LA -> risky A=100%, B=0% => NOT same as base A=0%,B=100%
    # MDP: -> risky A=33%, B=67% => INVARIANT (same as base)

    return table


# ============================================================
# Step 4: Polico invariance test
# ============================================================

def test_polico_invariance(base: dict) -> pd.DataFrame:
    """
    Test invariance in {A, B, Polico} universe.

    Polico = 0.5*A + 0.25*B + 0.25*cash.
    Expected: only MDP invariant.
    """
    print("\n--- Polico Universe {A, B, Polico} ---")
    pol = build_polico_universe(SIGMA_A, SIGMA_B, RHO_AB, POLICO_WEIGHTS)
    print(f"sigma_Polico={pol['sigma_P']:.2%}, "
          f"rho(A,Polico)={pol['rho_AP']:.3f}, "
          f"rho(B,Polico)={pol['rho_BP']:.3f}")
    print(f"Paper values: sigma_Polico≈11.46%, rho(A,P)≈98.2%, rho(B,P)≈65.5%")

    # Check against paper's reported values
    print(f"  Computed sigma_P={pol['sigma_P']:.4f} "
          f"({'matches' if abs(pol['sigma_P'] - 0.1146) < 0.002 else 'MISMATCH'})")

    pol_portfolios = solve_all_portfolios(pol["sigma"], pol["C"], pol["names"])

    print("\nPolico Universe Results:")
    for method, stats in pol_portfolios.items():
        w = stats["weights"]
        rc = stats["rc"]
        mapped = map_polico_exposures(w, pol["polico_composition"])
        print(f"  {method}: w={dict(w.round(3))}, RC={dict(rc.round(3))}, "
              f"Mapped A={mapped['A']:.1%}, B={mapped['B']:.1%}, "
              f"cash={mapped['cash']:.1%}")

    table = build_invariance_table(
        base["portfolios"], pol_portfolios,
        map_polico_exposures,
        map_kwargs={"polico_comp": pol["polico_composition"]},
        tol=0.03,  # Slightly relaxed tolerance for rounded paper values
    )
    print("\nPolico Invariance Table:")
    print(table.to_string())

    # Expected from paper:
    # EW: A=55%, B=45% => NOT invariant
    # ERC: A=41%, B=59% => NOT invariant
    # MV: A=17%, B=83% => NOT invariant
    # MDP: A=33%, B=67%, no Polico selected => INVARIANT

    return table


# ============================================================
# Consolidated summary
# ============================================================

def build_consolidated_summary(
    dup_table: pd.DataFrame,
    lev_table: pd.DataFrame,
    pol_table: pd.DataFrame,
) -> pd.DataFrame:
    """Build the 4×3 invariance compliance matrix."""
    methods = ["EW", "ERC", "MV", "MDP"]
    rows = []
    for method in methods:
        dup_inv = dup_table.loc[method, "Invariant"] if method in dup_table.index else "?"
        lev_inv = lev_table.loc[method, "Invariant"] if method in lev_table.index else "?"
        pol_inv = pol_table.loc[method, "Invariant"] if method in pol_table.index else "?"
        rows.append({
            "Method": method,
            "Duplication": dup_inv,
            "Leverage": lev_inv,
            "Polico": pol_inv,
        })
    return pd.DataFrame(rows).set_index("Method")


# ============================================================
# Main
# ============================================================

def run_exp_2() -> dict:
    """Run all invariance experiments and save results."""
    print("\n" + "=" * 70)
    print("EXPERIMENT 2: Synthetic Invariance Replication")
    print("=" * 70)

    # Step 1: Base universe
    base = solve_base_universe()

    # Step 2: Duplication
    dup_table = test_duplication_invariance(base)

    # Step 3: Leverage
    lev_table = test_leverage_invariance(base)

    # Step 4: Polico
    pol_table = test_polico_invariance(base)

    # Consolidated summary
    summary = build_consolidated_summary(dup_table, lev_table, pol_table)
    print("\n--- Consolidated Invariance Summary ---")
    print(summary.to_string())

    # Expected: MDP passes all, MV passes only duplication,
    # ERC passes only leverage, EW passes none
    paper_expected = {
        "EW": {"Duplication": "✗", "Leverage": "✗", "Polico": "✗"},
        "ERC": {"Duplication": "✗", "Leverage": "✓", "Polico": "✗"},
        "MV": {"Duplication": "✓", "Leverage": "✗", "Polico": "✗"},
        "MDP": {"Duplication": "✓", "Leverage": "✓", "Polico": "✓"},
    }
    print("\nPaper Expected Invariance Pattern:")
    expected_df = pd.DataFrame(paper_expected).T
    expected_df.index.name = "Method"
    print(expected_df.to_string())

    # Check agreement
    print("\nAgreement with Paper:")
    for method in ["EW", "ERC", "MV", "MDP"]:
        for inv_type in ["Duplication", "Leverage", "Polico"]:
            computed = summary.loc[method, inv_type]
            expected = paper_expected[method][inv_type]
            match = "✓" if computed == expected else f"MISMATCH(computed={computed})"
            print(f"  {method}/{inv_type}: {match}")

    # -------------------------------------------------------
    # Save results
    # -------------------------------------------------------
    base_results = {}
    for method, stats in base["portfolios"].items():
        base_results[method] = {
            "w_A": float(stats["weights"]["A"]),
            "w_B": float(stats["weights"]["B"]),
            "RC_A": float(stats["rc"]["A"]),
            "RC_B": float(stats["rc"]["B"]),
            "DR": round(stats["dr"], 4),
        }
    base_df = pd.DataFrame(base_results).T
    base_df.index.name = "Method"

    base_df.to_csv("results/exp_2_base_universe.csv")
    dup_table.to_csv("results/exp_2_duplication.csv")
    lev_table.to_csv("results/exp_2_leverage.csv")
    pol_table.to_csv("results/exp_2_polico.csv")
    summary.to_csv("results/exp_2_invariance_summary.csv")

    # -------------------------------------------------------
    # Visualizations
    # -------------------------------------------------------
    _generate_exp2_plots(base, dup_table, lev_table, pol_table, summary)

    print("\nResults saved to results/exp_2_*.csv")
    return {
        "base": base_results,
        "duplication": dup_table,
        "leverage": lev_table,
        "polico": pol_table,
        "summary": summary,
    }


def _generate_exp2_plots(base, dup_table, lev_table, pol_table, summary):
    """Generate visualization plots for Experiment 2."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Experiment 2: Invariance Replication Results", fontsize=14)
    methods = ["EW", "ERC", "MV", "MDP"]
    colors = ["#e74c3c", "#3498db", "#2ecc71", "#9b59b6"]
    method_colors = dict(zip(methods, colors))

    # Plot 1: Base universe weights
    ax = axes[0, 0]
    base_data = []
    for m in methods:
        w_A = base["portfolios"][m]["weights"]["A"]
        w_B = base["portfolios"][m]["weights"]["B"]
        base_data.append([w_A, w_B])
    base_arr = np.array(base_data)
    x = np.arange(len(methods))
    ax.bar(x - 0.2, base_arr[:, 0], 0.35, label="A", color="steelblue", alpha=0.8)
    ax.bar(x + 0.2, base_arr[:, 1], 0.35, label="B", color="coral", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_title("Base Universe {A,B} Weights")
    ax.set_ylabel("Weight")
    ax.legend()
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))

    # Plot 2: Risk contributions (base)
    ax = axes[0, 1]
    rc_data = []
    for m in methods:
        rc_A = base["portfolios"][m]["rc"]["A"]
        rc_B = base["portfolios"][m]["rc"]["B"]
        rc_data.append([rc_A, rc_B])
    rc_arr = np.array(rc_data)
    ax.bar(x - 0.2, rc_arr[:, 0], 0.35, label="RC_A", color="steelblue", alpha=0.8)
    ax.bar(x + 0.2, rc_arr[:, 1], 0.35, label="RC_B", color="coral", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_title("Base Universe Risk Contributions")
    ax.set_ylabel("Risk Contribution")
    ax.legend()
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))

    # Plot 3-5: Mapped exposures per invariance test
    for ax_idx, (inv_table, title) in enumerate(zip(
        [dup_table, lev_table, pol_table],
        ["Duplication {A1,A2,B}", "Leverage {LA,B}", "Polico {A,B,Polico}"]
    )):
        ax = axes[1, ax_idx]
        mapped_A = []
        mapped_B = []
        base_A = []
        base_B = []
        inv_labels = []
        for m in methods:
            if m in inv_table.index:
                ma = float(inv_table.loc[m, "Mapped A%"].replace("%", "")) / 100
                mb = float(inv_table.loc[m, "Mapped B%"].replace("%", "")) / 100
                ba = float(inv_table.loc[m, "Base A%"].replace("%", "")) / 100
                bb = float(inv_table.loc[m, "Base B%"].replace("%", "")) / 100
                inv_flag = inv_table.loc[m, "Invariant"]
                mapped_A.append(ma)
                mapped_B.append(mb)
                base_A.append(ba)
                base_B.append(bb)
                inv_labels.append(f"{m}\n{inv_flag}")

        x2 = np.arange(len(inv_labels))
        ax.bar(x2 - 0.2, mapped_A, 0.35, label="Mapped A", color="steelblue", alpha=0.8)
        ax.bar(x2 + 0.2, mapped_B, 0.35, label="Mapped B", color="coral", alpha=0.8)
        ax.scatter(x2 - 0.2, base_A, marker="x", color="navy", s=80, zorder=5,
                   linewidths=2, label="Base A")
        ax.scatter(x2 + 0.2, base_B, marker="x", color="darkred", s=80, zorder=5,
                   linewidths=2, label="Base B")
        ax.set_xticks(x2)
        ax.set_xticklabels(inv_labels)
        ax.set_title(f"{title}\nBars=Mapped, X=Base Target")
        ax.set_ylabel("Exposure")
        if ax_idx == 0:
            ax.legend(fontsize=8)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))

    # Plot 6: Consolidated invariance heatmap
    ax = axes[0, 2]
    compliance_map = {"✓": 1, "✗": 0}
    heat_data = []
    for method in methods:
        row = [
            compliance_map.get(summary.loc[method, "Duplication"], -1),
            compliance_map.get(summary.loc[method, "Leverage"], -1),
            compliance_map.get(summary.loc[method, "Polico"], -1),
        ]
        heat_data.append(row)

    heat_arr = np.array(heat_data)
    im = ax.imshow(heat_arr, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Duplication", "Leverage", "Polico"])
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods)
    ax.set_title("Invariance Compliance\n(Green=Pass, Red=Fail)")
    for i in range(len(methods)):
        for j in range(3):
            text = "✓" if heat_arr[i, j] == 1 else "✗"
            ax.text(j, i, text, ha="center", va="center", fontsize=18)
    plt.colorbar(im, ax=ax)

    plt.tight_layout()
    plt.savefig("results/exp_2_invariance_plots.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: results/exp_2_invariance_plots.png")


if __name__ == "__main__":
    results = run_exp_2()
    print("\n[Experiment 2 Complete]")
