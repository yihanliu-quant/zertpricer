"""zertpricer - pricing library for German retail structured products."""

from .analytic import implied_vol
from .batch import price_book
from .engines import AnalyticEngine, MonteCarloEngine, NotSupported, PricingEngine, PricingResult
from .greeks import bump_greeks, warrant_implied_vol
from .instruments import (
    BonusCertificate,
    DiscountCertificate,
    FactorCertificate,
    Instrument,
    KnockOut,
    Warrant,
)
from .market import Market
from .vol import FlatVol, SVIParams, SVISurface, TotalVarianceSurface, VolSurface, fit_svi

__version__ = "0.1.0"

_DEFAULT_ENGINE = AnalyticEngine()


def price(inst: Instrument, mkt: Market, engine: PricingEngine | None = None) -> PricingResult:
    """Price one instrument with ``engine`` (default: closed-form)."""
    return (engine or _DEFAULT_ENGINE).price(inst, mkt)


__all__ = [
    "AnalyticEngine",
    "BonusCertificate",
    "DiscountCertificate",
    "FactorCertificate",
    "FlatVol",
    "Instrument",
    "KnockOut",
    "Market",
    "MonteCarloEngine",
    "NotSupported",
    "PricingEngine",
    "PricingResult",
    "SVIParams",
    "SVISurface",
    "TotalVarianceSurface",
    "VolSurface",
    "Warrant",
    "bump_greeks",
    "fit_svi",
    "implied_vol",
    "price",
    "price_book",
    "warrant_implied_vol",
]
