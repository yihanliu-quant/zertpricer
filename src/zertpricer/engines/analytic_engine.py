"""Closed-form engine: BSM for vanillas, Reiner-Rubinstein for barriers."""

from __future__ import annotations

import numpy as np

from ..analytic import barrier_price, bs_greeks, bs_price
from ..instruments import (
    BonusCertificate,
    DiscountCertificate,
    FactorCertificate,
    KnockOut,
    Warrant,
)
from ..market import Market
from .base import NotSupported, PricingEngine, PricingResult


class AnalyticEngine(PricingEngine):
    name = "analytic"


@AnalyticEngine.handles(Warrant)
def _warrant(engine, inst: Warrant, mkt: Market) -> PricingResult:
    T = mkt.tau(inst.expiry)
    sigma = float(mkt.vol_at(inst.strike, T))
    args = (mkt.spot, inst.strike, T, mkt.rate, mkt.div_yield, sigma, inst.cp)
    pv = bs_price(*args) * inst.ratio
    greeks = {k: v * inst.ratio for k, v in bs_greeks(*args).items()}
    return PricingResult(pv=pv, greeks=greeks, details={"sigma": sigma, "T": T})


@AnalyticEngine.handles(DiscountCertificate)
def _discount(engine, inst: DiscountCertificate, mkt: Market) -> PricingResult:
    """min(S_T, cap) = S_T - max(S_T - cap, 0)  ->  e^{-qT} S - Call(cap)."""
    T = mkt.tau(inst.expiry)
    sigma = float(mkt.vol_at(inst.cap, T))
    args = (mkt.spot, inst.cap, T, mkt.rate, mkt.div_yield, sigma, 1)
    eq = float(np.exp(-mkt.div_yield * T))
    call = bs_price(*args)
    cg = bs_greeks(*args)
    pv = (mkt.spot * eq - call) * inst.ratio
    greeks = {
        "delta": (eq - cg["delta"]) * inst.ratio,
        "gamma": -cg["gamma"] * inst.ratio,
        "vega": -cg["vega"] * inst.ratio,
        "theta": (mkt.div_yield * mkt.spot * eq - cg["theta"]) * inst.ratio,
        "rho": -cg["rho"] * inst.ratio,
    }
    return PricingResult(
        pv=pv, greeks=greeks, details={"sigma": sigma, "T": T, "call_at_cap": call}
    )


@AnalyticEngine.handles(BonusCertificate)
def _bonus(engine, inst: BonusCertificate, mkt: Market) -> PricingResult:
    """Zero-strike call + down-and-out put(K=bonus, H=barrier) [- call(cap)]."""
    T = mkt.tau(inst.expiry)
    r, q, S = mkt.rate, mkt.div_yield, mkt.spot
    sig_b = float(mkt.vol_at(inst.bonus_level, T))
    dop = barrier_price(S, inst.bonus_level, inst.barrier, T, r, q, sig_b, -1, "down", "out")
    pv = S * float(np.exp(-q * T)) + dop
    details = {"T": T, "sigma_bonus": sig_b, "down_out_put": dop, "barrier_hit": S <= inst.barrier}
    if inst.cap is not None:
        sig_c = float(mkt.vol_at(inst.cap, T))
        call = bs_price(S, inst.cap, T, r, q, sig_c, 1)
        pv -= call
        details["call_at_cap"] = call
    return PricingResult(pv=pv * inst.ratio, details=details)


@AnalyticEngine.handles(KnockOut)
def _knockout(engine, inst: KnockOut, mkt: Market) -> PricingResult:
    """Turbo / Mini-Future = barrier option with barrier at/near strike.

    With expiry: down-and-out call (call) or up-and-out put (put) with rebate
    equal to the Stop-Loss buffer. Open-end: intrinsic value (the market
    convention; the issuer's Aufgeld for gap risk is a spread on top).
    """
    S, r, q = mkt.spot, mkt.rate, mkt.div_yield
    cp = inst.cp
    knocked = (S <= inst.barrier) if cp > 0 else (S >= inst.barrier)
    if inst.is_open_end:
        pv = inst.knockout_rebate if knocked else max(cp * (S - inst.strike), 0.0)
        return PricingResult(
            pv=pv * inst.ratio,
            greeks={"delta": 0.0 if knocked else cp * inst.ratio, "gamma": 0.0, "vega": 0.0},
            details={"knocked_out": knocked, "intrinsic": True},
        )
    if inst.barrier_monitoring == "close":
        # Daily-close Stop-Loss plus an intraday strike touch has no closed form; a BGK
        # shift ignoring the strike touch overstates the value by several percent.
        raise NotSupported("close-monitored Mini-Future with expiry: use MonteCarloEngine")
    T = mkt.tau(inst.expiry)
    sigma = float(mkt.vol_at(inst.strike, T))
    direction = "down" if cp > 0 else "up"
    pv = barrier_price(
        S, inst.strike, inst.barrier, T, r, q, sigma, cp, direction, "out", inst.knockout_rebate
    )
    return PricingResult(
        pv=pv * inst.ratio,
        details={"T": T, "sigma": sigma, "knocked_out": knocked, "rebate": inst.knockout_rebate},
    )


@AnalyticEngine.handles(FactorCertificate)
def _factor(engine, inst: FactorCertificate, mkt: Market) -> PricingResult:
    """Intraday fair value from the last close, before the next daily reset."""
    ret = mkt.spot / inst.last_close - 1.0
    lev = inst.sign * inst.factor
    if inst.reset_threshold is not None and lev * ret <= -inst.reset_threshold:
        # intraday reset: leverage is re-based at the threshold level
        reset_spot = inst.last_close * (1 - inst.sign * inst.reset_threshold / inst.factor)
        value_at_reset = inst.last_value * (1 - inst.reset_threshold)
        pv = value_at_reset * (1 + lev * (mkt.spot / reset_spot - 1.0))
        details = {"intraday_reset": True}
    else:
        pv = inst.last_value * (1 + lev * ret)
        details = {"intraday_reset": False}
    delta = inst.last_value * lev / inst.last_close
    return PricingResult(
        pv=max(pv, 0.0), greeks={"delta": delta, "gamma": 0.0, "vega": 0.0}, details=details
    )
