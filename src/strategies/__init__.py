"""Strategy package. Import new strategy modules here so @register runs."""
from src.strategies.base import STRATEGY_REGISTRY, Strategy, WeightStrategy, register
from src.strategies import baselines  # noqa: F401  (registers baseline strategies)
from src.strategies import residual_reversion  # noqa: F401
from src.strategies import credit_core  # noqa: F401
from src.strategies.baselines import BuyAndHold, EqualWeightLong, LiquidBasketHold, MomentumLongShort, NoTrade
from src.strategies.residual_reversion import ResidualReversion
from src.strategies.credit_core import CompositeStrategy, CreditCoreDial, DurationDial, InSampleMax, ValueCreditCore

__all__ = [
    "STRATEGY_REGISTRY", "Strategy", "WeightStrategy", "register",
    "NoTrade", "BuyAndHold", "LiquidBasketHold", "EqualWeightLong", "MomentumLongShort", "ResidualReversion",
    "CompositeStrategy", "CreditCoreDial", "DurationDial", "InSampleMax", "ValueCreditCore",
]
