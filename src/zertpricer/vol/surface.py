"""Implied volatility surfaces.

All surfaces are parameterised in log-forward-moneyness ``k = ln(K / F(T))``
and expiry ``T`` (years). Interpolation across expiries is linear in total
variance ``w = sigma^2 T`` at fixed ``k``, which is the standard choice and
keeps the surface calendar-arbitrage-free as long as the input slices are.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

_MIN_T = 1.0 / 365.0


class VolSurface(ABC):
    """Interface: total variance and vol as functions of (k, T)."""

    @abstractmethod
    def total_variance(self, k, T): ...

    def vol(self, k, T):
        k = np.asarray(k, dtype=float)
        T = np.maximum(np.asarray(T, dtype=float), _MIN_T)
        w = self.total_variance(k, T)
        return np.sqrt(np.maximum(w, 1e-12) / T)


@dataclass(frozen=True)
class FlatVol(VolSurface):
    sigma: float

    def total_variance(self, k, T):
        k, T = np.broadcast_arrays(np.asarray(k, float), np.asarray(T, float))
        return np.full(k.shape, self.sigma**2) * np.maximum(T, _MIN_T)

    def vol(self, k, T):
        k, T = np.broadcast_arrays(np.asarray(k, float), np.asarray(T, float))
        return np.full(k.shape, self.sigma)


@dataclass(frozen=True)
class ShiftedVol(VolSurface):
    """Parallel shift of another surface (used for vega bumps)."""

    base: VolSurface
    shift: float

    def vol(self, k, T):
        return np.maximum(self.base.vol(k, T) + self.shift, 1e-6)

    def total_variance(self, k, T):
        T = np.maximum(np.asarray(T, float), _MIN_T)
        return self.vol(k, T) ** 2 * T


class _SliceSurface(VolSurface):
    """Common expiry interpolation for surfaces defined slice-by-slice."""

    expiries: np.ndarray  # sorted, positive

    @abstractmethod
    def _slice_w(self, idx: int, k: np.ndarray) -> np.ndarray:
        """Total variance of slice ``idx`` at log-moneyness ``k``."""

    def total_variance(self, k, T):
        k, T = np.broadcast_arrays(np.asarray(k, float), np.asarray(T, float))
        T = np.maximum(T, _MIN_T)
        out = np.empty(k.shape)
        Ts = self.expiries
        n = len(Ts)
        # positions: idx such that Ts[idx-1] < T <= Ts[idx]
        idx = np.searchsorted(Ts, T, side="left")
        for i in np.unique(idx):
            m = idx == i
            kk, tt = k[m], T[m]
            if i == 0:
                # before first slice: constant vol extrapolation -> w scales with T
                out[m] = self._slice_w(0, kk) * tt / Ts[0]
            elif i == n:
                out[m] = self._slice_w(n - 1, kk) * tt / Ts[n - 1]
            else:
                w0 = self._slice_w(i - 1, kk)
                w1 = self._slice_w(i, kk)
                a = (tt - Ts[i - 1]) / (Ts[i] - Ts[i - 1])
                out[m] = (1 - a) * w0 + a * w1
        return out


class TotalVarianceSurface(_SliceSurface):
    """Cubic spline in log-moneyness on total variance per slice.

    Parameters
    ----------
    expiries : sequence of T (years)
    log_moneyness : sequence (one array per expiry) of k = ln(K/F)
    vols : sequence (one array per expiry) of implied vols at those k

    Beyond the quoted strike range the vol is extrapolated flat.
    """

    def __init__(
        self,
        expiries: Sequence[float],
        log_moneyness: Sequence[Sequence[float]],
        vols: Sequence[Sequence[float]],
    ):
        order = np.argsort(expiries)
        self.expiries = np.asarray(expiries, float)[order]
        if np.any(self.expiries <= 0):
            raise ValueError("expiries must be positive")
        self._splines: list[CubicSpline] = []
        self._kmin: list[float] = []
        self._kmax: list[float] = []
        for i in order:
            k = np.asarray(log_moneyness[i], float)
            v = np.asarray(vols[i], float)
            if k.shape != v.shape or k.ndim != 1 or len(k) < 2:
                raise ValueError("each slice needs >=2 (k, vol) points")
            ks = np.argsort(k)
            k, v = k[ks], v[ks]
            w = v**2 * self.expiries[len(self._splines)]
            self._splines.append(CubicSpline(k, w, bc_type="natural"))
            self._kmin.append(float(k[0]))
            self._kmax.append(float(k[-1]))

    def _slice_w(self, idx, k):
        kc = np.clip(k, self._kmin[idx], self._kmax[idx])
        return np.maximum(self._splines[idx](kc), 1e-12)


@dataclass(frozen=True)
class SVIParams:
    """Gatheral's raw SVI: w(k) = a + b (rho (k-m) + sqrt((k-m)^2 + sigma^2))."""

    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def __post_init__(self):
        if self.b < 0 or abs(self.rho) >= 1 or self.sigma <= 0:
            raise ValueError("need b >= 0, |rho| < 1, sigma > 0")
        if self.a + self.b * self.sigma * np.sqrt(1 - self.rho**2) < 0:
            raise ValueError("SVI slice has negative minimum total variance")

    def w(self, k):
        k = np.asarray(k, float)
        d = k - self.m
        return self.a + self.b * (self.rho * d + np.sqrt(d * d + self.sigma**2))


def fit_svi(k, w, x0: SVIParams | None = None) -> SVIParams:
    """Least-squares fit of raw SVI to total variances ``w`` at log-moneyness ``k``."""
    k = np.asarray(k, float)
    w = np.asarray(w, float)
    if x0 is None:
        x0 = SVIParams(a=float(w.min()) * 0.5, b=0.1, rho=-0.3, m=0.0, sigma=0.1)

    def resid(p):
        a, b, rho, m, s = p
        d = k - m
        return a + b * (rho * d + np.sqrt(d * d + s * s)) - w

    res = least_squares(
        resid,
        x0=[x0.a, x0.b, x0.rho, x0.m, x0.sigma],
        bounds=([-1.0, 0.0, -0.999, -2.0, 1e-4], [2.0, 5.0, 0.999, 2.0, 5.0]),
    )
    a, b, rho, m, s = res.x
    return SVIParams(float(a), float(b), float(rho), float(m), float(s))


class SVISurface(_SliceSurface):
    """One SVI slice per expiry, linear-in-total-variance between expiries."""

    def __init__(self, slices: dict[float, SVIParams]):
        Ts = np.asarray(sorted(slices), float)
        if np.any(Ts <= 0):
            raise ValueError("expiries must be positive")
        self.expiries = Ts
        self._params = [slices[t] for t in sorted(slices)]

    def _slice_w(self, idx, k):
        return self._params[idx].w(k)
