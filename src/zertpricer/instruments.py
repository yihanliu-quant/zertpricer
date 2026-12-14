"""Instrument object model.

Instruments are immutable, pure-data descriptions of contract terms
(the Endgültige Bedingungen). They contain no pricing logic; pricing
engines consume them. This mirrors the Instrument / Valuation split in
trading systems such as Front Arena.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Literal

OptionType = Literal["call", "put"]


def _cp(option_type: OptionType) -> int:
    """+1 for call, -1 for put."""
    if option_type == "call":
        return 1
    if option_type == "put":
        return -1
    raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")


@dataclass(frozen=True)
class Instrument:
    underlying: str
    isin: str = field(default="", kw_only=True)

    @property
    def product_type(self) -> str:
        return type(self).__name__


@dataclass(frozen=True)
class Warrant(Instrument):
    """Optionsschein: securitised vanilla option with a Bezugsverhältnis."""

    option_type: OptionType
    strike: float
    expiry: date
    ratio: float = 0.1  # Bezugsverhältnis, e.g. 0.1 = 10 warrants per share

    def __post_init__(self) -> None:
        _cp(self.option_type)
        if self.strike <= 0 or self.ratio <= 0:
            raise ValueError("strike and ratio must be positive")

    @property
    def cp(self) -> int:
        return _cp(self.option_type)


@dataclass(frozen=True)
class DiscountCertificate(Instrument):
    """Discount-Zertifikat: long underlying, short call at cap.

    Payoff at expiry: ratio * min(S_T, cap).
    """

    cap: float
    expiry: date
    ratio: float = 1.0

    def __post_init__(self) -> None:
        if self.cap <= 0 or self.ratio <= 0:
            raise ValueError("cap and ratio must be positive")


@dataclass(frozen=True)
class BonusCertificate(Instrument):
    """Bonus-Zertifikat: long underlying + down-and-out put (strike = bonus level,
    barrier = Barriere). Optional cap makes it a Capped Bonus.

    Payoff at expiry:
        barrier never touched: ratio * max(S_T, bonus_level)   [capped at cap]
        barrier touched:       ratio * S_T                      [capped at cap]
    """

    bonus_level: float
    barrier: float
    expiry: date
    ratio: float = 1.0
    cap: float | None = None

    def __post_init__(self) -> None:
        if not 0 < self.barrier < self.bonus_level:
            raise ValueError("need 0 < barrier < bonus_level")
        if self.cap is not None and self.cap < self.bonus_level:
            raise ValueError("cap must be >= bonus_level")
        if self.ratio <= 0:
            raise ValueError("ratio must be positive")


@dataclass(frozen=True)
class KnockOut(Instrument):
    """Knock-Out-Produkt: Turbo, Open-End Turbo or Mini-Future.

    * strike  = Basispreis / Finanzierungslevel
    * barrier = Knock-Out-Barriere (Turbo: barrier == strike;
                Mini-Future: Stop-Loss, barrier > strike for calls)
    * expiry  = None for Open-End products (strike is rolled daily,
                see zertpricer.lifecycle.roll_knockout)
    * financing_spread = issuer's Aufschlag on the reference rate
    * barrier_monitoring = "continuous" (intraday, the default) or "close"
      (close-monitored Mini-Future: the Stop-Loss is only observed at the daily
      close, but an intraday touch of the *strike* still terminates the
      product with a total loss)

    On knock-out the holder receives ratio * max(cp*(barrier - strike), 0)
    (zero for a classic Turbo, the Stop-Loss buffer for a Mini-Future).
    """

    option_type: OptionType
    strike: float
    barrier: float
    expiry: date | None = None
    ratio: float = 0.01
    financing_spread: float = 0.02
    barrier_monitoring: Literal["continuous", "close"] = "continuous"

    def __post_init__(self) -> None:
        cp = _cp(self.option_type)
        if self.strike <= 0 or self.barrier <= 0 or self.ratio <= 0:
            raise ValueError("strike, barrier and ratio must be positive")
        if cp * (self.barrier - self.strike) < 0:
            raise ValueError("call barrier must be >= strike, put barrier must be <= strike")
        if self.barrier_monitoring not in ("continuous", "close"):
            raise ValueError("barrier_monitoring must be 'continuous' or 'close'")
        if self.barrier_monitoring == "close" and self.barrier == self.strike:
            raise ValueError("close-monitored products need a Stop-Loss beyond the strike")

    @property
    def cp(self) -> int:
        return _cp(self.option_type)

    @property
    def is_open_end(self) -> bool:
        return self.expiry is None

    @property
    def kind(self) -> str:
        if self.barrier == self.strike:
            return "open_end_turbo" if self.is_open_end else "turbo"
        return (
            "close_monitored_mini_future" if self.barrier_monitoring == "close" else "mini_future"
        )

    @property
    def knockout_rebate(self) -> float:
        """Residual value per unit paid when the barrier is hit."""
        return max(self.cp * (self.barrier - self.strike), 0.0)


@dataclass(frozen=True)
class FactorCertificate(Instrument):
    """Faktor-Zertifikat: constant daily leverage on the underlying's daily return.

    Value is reset every close:
        V_t = V_{t-1} * (1 + dir*factor*r_t - (factor-1)*(ref_rate+spread)*dt)   (long)
    Intraday value = last_value * (1 + dir*factor*(S/last_close - 1)).
    """

    factor: int
    direction: Literal["long", "short"]
    last_value: float
    last_close: float
    financing_spread: float = 0.01
    reset_threshold: float = 0.5  # intraday reset if loss on the day exceeds this fraction

    def __post_init__(self) -> None:
        if self.factor < 1:
            raise ValueError("factor must be >= 1")
        if self.direction not in ("long", "short"):
            raise ValueError("direction must be 'long' or 'short'")
        if self.last_value <= 0 or self.last_close <= 0:
            raise ValueError("last_value and last_close must be positive")

    @property
    def sign(self) -> int:
        return 1 if self.direction == "long" else -1
