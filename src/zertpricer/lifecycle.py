"""Daily lifecycle events that change instrument terms.

These are the operational routines an issuer's trading desk runs every day:

* :func:`roll_knockout`   - overnight financing: adjust Basispreis of open-end
                            Knock-Outs (Turbo / Mini-Future)
* :func:`adjust_stop_loss` - periodic (typically monthly) re-setting of the
                            Mini-Future Stop-Loss relative to the financing level
* :func:`check_knockout`   - intraday barrier monitoring against a low/high
* :func:`factor_daily_close` / :func:`factor_path` - daily reset of a
                            Faktor-Zertifikat and path simulation
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .instruments import FactorCertificate, KnockOut

TRADING_DAYS = 252


# --------------------------------------------------------------------------
# Knock-Outs
# --------------------------------------------------------------------------
def roll_knockout(
    ko: KnockOut, ref_rate: float, days: int = 1, basis: int = 360, round_to: int | None = None
) -> KnockOut:
    """Roll the financing level of an open-end Knock-Out by ``days`` calendar days.

    Long (call): holder is financed by the issuer -> strike grows by
        (ref_rate + spread) * days/basis.
    Short (put): holder is synthetically short -> strike moves by
        (ref_rate - spread) * days/basis (may fall when the spread exceeds
        the reference rate, i.e. negative-carry regimes).

    A classic Turbo (barrier == strike) keeps barrier == strike after the roll.
    """
    if not ko.is_open_end:
        raise ValueError("only open-end Knock-Outs are rolled")
    acc = days / basis
    if ko.cp > 0:
        new_strike = ko.strike * (1 + (ref_rate + ko.financing_spread) * acc)
    else:
        new_strike = ko.strike * (1 + (ref_rate - ko.financing_spread) * acc)
    if round_to is not None:
        new_strike = round(new_strike, round_to)
    new_barrier = new_strike if ko.barrier == ko.strike else ko.barrier
    if ko.cp * (new_barrier - new_strike) < 0:
        raise ValueError("financing level would cross the Stop-Loss; call adjust_stop_loss() first")
    return replace(ko, strike=new_strike, barrier=new_barrier)


def adjust_stop_loss(ko: KnockOut, buffer: float = 0.03, round_to: int | None = None) -> KnockOut:
    """Re-set the Mini-Future Stop-Loss to ``strike * (1 +/- buffer)``."""
    if ko.barrier == ko.strike:
        raise ValueError("classic Turbo has no separate Stop-Loss")
    new_barrier = ko.strike * (1 + ko.cp * buffer)
    if round_to is not None:
        new_barrier = round(new_barrier, round_to)
    return replace(ko, barrier=new_barrier)


def check_knockout(ko: KnockOut, low: float, high: float) -> bool:
    """True if the underlying's intraday range touched the barrier."""
    return low <= ko.barrier if ko.cp > 0 else high >= ko.barrier


def financing_cost_per_day(ko: KnockOut, ref_rate: float, basis: int = 360) -> float:
    """Daily change of the strike in underlying units (what the holder pays overnight)."""
    rate = ref_rate + ko.financing_spread if ko.cp > 0 else ref_rate - ko.financing_spread
    return ko.strike * rate / basis


# --------------------------------------------------------------------------
# Faktor-Zertifikate
# --------------------------------------------------------------------------
def _factor_step(value, ret, sign, factor, cost_per_day, threshold):
    """One daily reset. ``value`` and ``ret`` broadcast (vectorised over paths)."""
    lev = sign * factor
    eff = lev * ret
    if threshold is not None:
        # intraday reset: cap the loss on any single day at ``threshold``
        eff = np.maximum(eff, -threshold)
    return value * (1 + eff - cost_per_day)


def factor_daily_close(
    cert: FactorCertificate, close: float, ref_rate: float = 0.0, dt: float = 1 / TRADING_DAYS
) -> FactorCertificate:
    """Apply one end-of-day reset and return the certificate with updated reference values."""
    ret = close / cert.last_close - 1.0
    cost = (cert.factor - 1) * (ref_rate + cert.financing_spread) * dt
    if cert.sign < 0:  # short: also pays the borrow, receives no carry
        cost = (cert.factor + 1) * (ref_rate + cert.financing_spread) * dt
    new_value = float(
        _factor_step(cert.last_value, ret, cert.sign, cert.factor, cost, cert.reset_threshold)
    )
    return replace(cert, last_value=max(new_value, 0.0), last_close=close)


def factor_path(
    cert: FactorCertificate,
    daily_returns: np.ndarray,
    ref_rate: float = 0.0,
    dt: float = 1 / TRADING_DAYS,
) -> np.ndarray:
    """Certificate values after each daily return. Shape (..., n_days), starts from last_value."""
    rets = np.asarray(daily_returns, float)
    if cert.sign > 0:
        cost = (cert.factor - 1) * (ref_rate + cert.financing_spread) * dt
    else:
        cost = (cert.factor + 1) * (ref_rate + cert.financing_spread) * dt
    n = rets.shape[-1]
    out = np.empty_like(rets)
    value = np.full(rets.shape[:-1], float(cert.last_value))
    for i in range(n):
        value = _factor_step(
            value, rets[..., i], cert.sign, cert.factor, cost, cert.reset_threshold
        )
        value = np.maximum(value, 0.0)
        out[..., i] = value
    return out


def volatility_drag(daily_returns: np.ndarray, factor: int) -> tuple[float, float]:
    """Compare a constant-leverage product with naive ``factor``-times buy-and-hold.

    Returns (factor_certificate_return, naive_leveraged_return) over the path,
    ignoring financing. The gap is the path-dependency / volatility drag.
    """
    rets = np.asarray(daily_returns, float)
    cert = float(np.prod(1 + factor * rets) - 1)
    naive = float(factor * (np.prod(1 + rets) - 1))
    return cert, naive
