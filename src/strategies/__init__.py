"""Strategy package. Import new strategy modules here so @register runs."""
from src.strategies.base import STRATEGY_REGISTRY, Strategy, WeightStrategy, register
from src.strategies import baselines  # noqa: F401  (registers baseline strategies)
from src.strategies import hedged_credit, vol_managed  # noqa: F401
from src.strategies import residual_reversion, credit_core  # noqa: F401
from src.strategies import team_book  # noqa: F401
from src.strategies.baselines import BuyAndHold, EqualWeightLong, MomentumLongShort, NoTrade
from src.strategies.combined import CombinedBook
from src.strategies.hedged_credit import HedgedCreditBase
from src.strategies.vol_managed import VolManagedCredit
from src.strategies.team_book import TeamBook
from src.strategies.residual_reversion import ResidualReversion
from src.strategies.credit_core import (CompositeStrategy, CreditCoreDial, CreditRV, DurationDial, EqualRiskBook,
                                        ValueCreditCore)

__all__ = [
    "STRATEGY_REGISTRY", "Strategy", "WeightStrategy", "register",
    "NoTrade", "BuyAndHold", "EqualWeightLong", "MomentumLongShort",
    "HedgedCreditBase", "VolManagedCredit", "CombinedBook",
    "ResidualReversion", "ValueCreditCore", "DurationDial", "CompositeStrategy", "CreditCoreDial",
    "EqualRiskBook", "CreditRV", "TeamBook",
]
