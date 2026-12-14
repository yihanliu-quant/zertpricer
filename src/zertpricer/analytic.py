"""Closed-form building blocks (all NumPy-vectorised).

* Black-Scholes-Merton price, greeks, implied vol
* Reiner-Rubinstein / Haug single-barrier options with rebate

Conventions: ``cp`` is +1 for call, -1 for put. ``r`` is the continuously
compounded rate, ``q`` the continuous dividend yield, ``T`` in years.
Vega is per unit of vol (multiply by 0.01 for "per vol point"), theta is
per year (divide by 365 for per calendar day).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

N = norm.cdf
n = norm.pdf

_BGK_BETA = 0.5826  # Broadie-Glasserman-Kou continuity correction


def _arrays(*xs):
    return np.broadcast_arrays(*[np.asarray(x, dtype=float) for x in xs])


def _out(x):
    return float(x) if np.ndim(x) == 0 else x


# --------------------------------------------------------------------------
# Black-Scholes-Merton
# --------------------------------------------------------------------------
def _d1d2(S, K, T, r, q, sigma):
    sqT = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqT)
    return d1, d1 - sigma * sqT


def bs_price(S, K, T, r, q, sigma, cp):
    S, K, T, r, q, sigma, cp = _arrays(S, K, T, r, q, sigma, cp)
    out = np.maximum(cp * (S - K), 0.0)  # expiry value
    live = T > 0
    if np.any(live):
        with np.errstate(divide="ignore", invalid="ignore"):
            d1, d2 = _d1d2(S, K, np.where(live, T, 1.0), r, q, sigma)
            val = cp * (S * np.exp(-q * T) * N(cp * d1) - K * np.exp(-r * T) * N(cp * d2))
        out = np.where(live, val, out)
    return _out(out)


def bs_greeks(S, K, T, r, q, sigma, cp) -> dict:
    S, K, T, r, q, sigma, cp = _arrays(S, K, T, r, q, sigma, cp)
    T = np.maximum(T, 1e-12)
    d1, d2 = _d1d2(S, K, T, r, q, sigma)
    sqT = np.sqrt(T)
    eq, er = np.exp(-q * T), np.exp(-r * T)
    delta = cp * eq * N(cp * d1)
    gamma = eq * n(d1) / (S * sigma * sqT)
    vega = S * eq * n(d1) * sqT
    theta = (
        -S * eq * n(d1) * sigma / (2 * sqT)
        - cp * r * K * er * N(cp * d2)
        + cp * q * S * eq * N(cp * d1)
    )
    rho = cp * K * T * er * N(cp * d2)
    g = dict(delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho)
    return {k: _out(v) for k, v in g.items()}


def implied_vol(price, S, K, T, r, q, cp, lo=1e-6, hi=5.0):
    """Implied BSM vol via Brent. Returns NaN where price violates no-arbitrage bounds."""
    price, S, K, T, r, q, cp = _arrays(price, S, K, T, r, q, cp)

    def _solve(p, s, k, t, rr, qq, c):
        if t <= 0:
            return np.nan
        intrinsic = max(c * (s * np.exp(-qq * t) - k * np.exp(-rr * t)), 0.0)
        upper = s * np.exp(-qq * t) if c > 0 else k * np.exp(-rr * t)
        if p < intrinsic - 1e-12 or p > upper + 1e-12:
            return np.nan
        if p - intrinsic < 1e-12:
            return lo

        def f(sig):
            return bs_price(s, k, t, rr, qq, sig, c) - p

        try:
            return brentq(f, lo, hi, xtol=1e-12, maxiter=200)
        except ValueError:
            return np.nan

    return _out(np.vectorize(_solve)(price, S, K, T, r, q, cp))


# --------------------------------------------------------------------------
# Single barrier options (Reiner & Rubinstein 1991, as in Haug ch. 4)
# --------------------------------------------------------------------------
def barrier_price(S, K, H, T, r, q, sigma, cp, direction, knock, rebate=0.0):
    """Continuously monitored single-barrier option.

    direction : "down" | "up"   (barrier below / above spot)
    knock     : "in" | "out"
    rebate    : for "out" options paid at the hit time; for "in" options paid
                at expiry if the barrier was never hit.
    """
    if direction not in ("down", "up") or knock not in ("in", "out"):
        raise ValueError("direction in {'down','up'}, knock in {'in','out'}")
    S, K, H, T, r, q, sigma, cp, R = _arrays(S, K, H, T, r, q, sigma, cp, rebate)
    eta = 1.0 if direction == "down" else -1.0
    phi = cp

    breached = (S <= H) if direction == "down" else (S >= H)
    vanilla = bs_price(S, K, T, r, q, sigma, cp)
    intrinsic = np.maximum(cp * (S - K), 0.0)

    Tp = np.where(T > 0, T, 1.0)  # placeholder to keep formulas finite
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        b = r - q
        vsq = sigma * np.sqrt(Tp)
        mu = (b - 0.5 * sigma**2) / sigma**2
        lam = np.sqrt(mu**2 + 2.0 * r / sigma**2)
        x1 = np.log(S / K) / vsq + (1 + mu) * vsq
        x2 = np.log(S / H) / vsq + (1 + mu) * vsq
        y1 = np.log(H * H / (S * K)) / vsq + (1 + mu) * vsq
        y2 = np.log(H / S) / vsq + (1 + mu) * vsq
        z = np.log(H / S) / vsq + lam * vsq
        dS = S * np.exp((b - r) * Tp)
        dK = K * np.exp(-r * Tp)
        HS = H / S
        A = phi * dS * N(phi * x1) - phi * dK * N(phi * x1 - phi * vsq)
        B = phi * dS * N(phi * x2) - phi * dK * N(phi * x2 - phi * vsq)
        C = phi * dS * HS ** (2 * (mu + 1)) * N(eta * y1) - phi * dK * HS ** (2 * mu) * N(
            eta * y1 - eta * vsq
        )
        D = phi * dS * HS ** (2 * (mu + 1)) * N(eta * y2) - phi * dK * HS ** (2 * mu) * N(
            eta * y2 - eta * vsq
        )
        E = (
            R
            * np.exp(-r * Tp)
            * (N(eta * x2 - eta * vsq) - HS ** (2 * mu) * N(eta * y2 - eta * vsq))
        )
        F = R * (
            HS ** (mu + lam) * N(eta * z) + HS ** (mu - lam) * N(eta * z - 2 * eta * lam * vsq)
        )

    K_gt_H = K > H
    is_call = cp > 0
    down = direction == "down"
    if knock == "in":
        if down:
            val = np.where(
                is_call,
                np.where(K_gt_H, C + E, A - B + D + E),
                np.where(K_gt_H, B - C + D + E, A + E),
            )
        else:
            val = np.where(
                is_call,
                np.where(K_gt_H, A + E, B - C + D + E),
                np.where(K_gt_H, A - B + D + E, C + E),
            )
        val = np.where(T > 0, val, R)
        val = np.where(breached, vanilla, val)
    else:
        if down:
            val = np.where(
                is_call,
                np.where(K_gt_H, A - C + F, B - D + F),
                np.where(K_gt_H, A - B + C - D + F, F),
            )
        else:
            val = np.where(
                is_call,
                np.where(K_gt_H, F, A - B + C - D + F),
                np.where(K_gt_H, B - D + F, A - C + F),
            )
        val = np.where(T > 0, val, intrinsic)
        val = np.where(breached, R, val)
    return _out(val)


def bgk_shift(H, sigma, dt, direction):
    """Barrier to monitor at discrete steps ``dt`` so the result matches the
    continuously monitored price with barrier ``H`` (Broadie-Glasserman-Kou 1997).

    Discrete monitoring misses crossings between observation dates, so the
    barrier is moved *towards* the spot: up for a down barrier, down for an up barrier.
    """
    sign = 1.0 if direction == "down" else -1.0
    return H * np.exp(sign * _BGK_BETA * sigma * np.sqrt(dt))
