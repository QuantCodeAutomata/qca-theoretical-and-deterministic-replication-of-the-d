"""
Core source modules for DR/MDP theoretical and empirical replication.
"""
from src.diversification import (
    portfolio_volatility,
    weighted_average_volatility,
    diversification_ratio,
    weighted_average_correlation,
    concentration_ratio,
    dr_decomposition_check,
    dr_composition,
    asset_to_portfolio_correlation,
    risk_contributions,
)
from src.optimizers import (
    mdp_qp,
    mv_qp,
    erc_optimizer,
    ew_weights,
)
from src.covariance import (
    make_covariance,
    random_positive_definite,
    psd_shrink_correlation,
)
from src.metrics import (
    annualized_return,
    annualized_volatility,
    annualized_sharpe,
    annualized_tracking_error,
    one_way_turnover,
)
