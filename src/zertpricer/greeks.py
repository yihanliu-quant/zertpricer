"""Bump-and-revalue greeks, engine-agnostic.

Works with any :class:`PricingEngine`. For Monte Carlo engines the seed is
fixed per call, so bumps use common random numbers and the finite
differences are smooth.
"""

from __future__ import annotations

from .analytic import implied_vol
from .engines.base import PricingEngine
from .instruments import Instrument, Warrant
from .market import Market


def warrant_implied_vol(w: Warrant, mkt: Market, quoted_price: float) -> float:
    """Implied vol of an Optionsschein from its quoted price (per warrant, incl. ratio).

    Returns NaN if the quote violates no-arbitrage bounds.
    """
    T = mkt.tau(w.expiry)
    return implied_vol(quoted_price / w.ratio, mkt.spot, w.strike, T, mkt.rate, mkt.div_yield, w.cp)


def bump_greeks(
    inst: Instrument,
    mkt: Market,
    engine: PricingEngine,
    *,
    spot_rel: float = 0.01,
    vol_abs: float = 0.01,
    rate_abs: float = 1e-4,
    theta_days: int = 1,
) -> dict[str, float]:
    """Central differences in spot (delta, gamma), vol (vega), rate (rho); forward in time (theta).

    Units match :mod:`zertpricer.analytic`: vega per unit vol, rho per unit
    rate, theta per year (scaled from the ``theta_days`` step).
    """
    base = engine.price(inst, mkt).pv
    up = engine.price(inst, mkt.bump(spot_mult=1 + spot_rel)).pv
    dn = engine.price(inst, mkt.bump(spot_mult=1 - spot_rel)).pv
    dS = mkt.spot * spot_rel
    out = {
        "delta": (up - dn) / (2 * dS),
        "gamma": (up - 2 * base + dn) / dS**2,
    }
    v_up = engine.price(inst, mkt.bump(vol_shift=vol_abs)).pv
    v_dn = engine.price(inst, mkt.bump(vol_shift=-vol_abs)).pv
    out["vega"] = (v_up - v_dn) / (2 * vol_abs)
    r_up = engine.price(inst, mkt.bump(rate_shift=rate_abs)).pv
    r_dn = engine.price(inst, mkt.bump(rate_shift=-rate_abs)).pv
    out["rho"] = (r_up - r_dn) / (2 * rate_abs)
    later = engine.price(inst, mkt.bump(days=theta_days)).pv
    out["theta"] = (later - base) / (theta_days / 365.0)
    return out
