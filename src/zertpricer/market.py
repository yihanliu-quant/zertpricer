"""Market data snapshot: spot, flat rates, dividend yield, vol surface."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date, timedelta

import numpy as np

from .vol import FlatVol, ShiftedVol, VolSurface

DAY_COUNT = 365.0


@dataclass(frozen=True)
class Market:
    valuation_date: date
    spot: float
    rate: float = 0.0  # continuously compounded, flat
    div_yield: float = 0.0  # continuous dividend yield, flat
    vol: VolSurface = field(default_factory=lambda: FlatVol(0.2))

    def __post_init__(self):
        if self.spot <= 0:
            raise ValueError("spot must be positive")

    # --- time -----------------------------------------------------------
    def tau(self, expiry: date | None) -> float | None:
        """Year fraction ACT/365 to ``expiry`` (None for open-end products)."""
        if expiry is None:
            return None
        return max((expiry - self.valuation_date).days / DAY_COUNT, 0.0)

    # --- curves ---------------------------------------------------------
    def discount(self, T):
        return np.exp(-self.rate * np.asarray(T, float))

    def forward(self, T):
        return self.spot * np.exp((self.rate - self.div_yield) * np.asarray(T, float))

    def vol_at(self, strike, T):
        """Implied vol for absolute strike(s) and expiry T (years)."""
        T = np.asarray(T, float)
        k = np.log(np.asarray(strike, float) / self.forward(T))
        return self.vol.vol(k, T)

    # --- bumps (used by bump-and-revalue greeks) --------------------------
    def bump(
        self,
        *,
        spot_mult: float = 1.0,
        vol_shift: float = 0.0,
        rate_shift: float = 0.0,
        days: int = 0,
    ) -> Market:
        vol = self.vol if vol_shift == 0.0 else ShiftedVol(self.vol, vol_shift)
        return replace(
            self,
            spot=self.spot * spot_mult,
            rate=self.rate + rate_shift,
            vol=vol,
            valuation_date=self.valuation_date + timedelta(days=days),
        )
