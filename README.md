# Diversification Ratio and Most Diversified Portfolio — Replication

Replication of the Diversification Ratio (DR) and Most Diversified Portfolio (MDP)
from Choueifaty & Coignard (2008) and related work. Covers theoretical validation,
synthetic invariance tests, empirical backtests, and Fama-French factor regressions.

## Structure

```
repo/
├── data/             # Data loading and synthetic fixture generation
├── src/              # Core implementation (optimizers, diversification, metrics)
├── exp/              # Experiment scripts
├── tests/            # pytest tests
├── results/          # Tables, plots, RESULTS.md
├── README.md
├── requirements.txt
└── .gitignore
```

## Experiments

| ID    | Title |
|-------|-------|
| exp_1 | Theoretical DR/MDP replication (formulas, decomposition, KKT, core properties) |
| exp_2 | Synthetic invariance replication (duplication, leverage, Polico) |
| exp_3 | Empirical backtest on MSCI World 1999–2010 (synthetic proxy) |
| exp_4 | PSD-shrinkage robustness backtest (50% shrink toward identity) |
| exp_5 | Fama-French three-factor regression for EW, ERC, MV, MDP |

## Setup

```bash
pip install -r requirements.txt
```

## Running experiments

```bash
python exp/exp_1_theoretical.py
python exp/exp_2_invariance.py
python exp/exp_3_empirical.py
python exp/exp_4_psd_shrinkage.py
python exp/exp_5_factor_regression.py
```

## Running tests

```bash
pytest tests/ -v
```

## Key references

- Choueifaty, Y., & Coignard, Y. (2008). Toward maximum diversification.
  *Journal of Portfolio Management*, 35(1), 40–51.
- Maillard, S., Roncalli, T., & Teiletche, J. (2010). The properties of equally
  weighted risk contributions portfolios. *Journal of Portfolio Management*, 36(4), 60–70.
- Fama, E., & French, K. (1993). Common risk factors in the returns on stocks and bonds.
  *Journal of Financial Economics*, 33(1), 3–56.
