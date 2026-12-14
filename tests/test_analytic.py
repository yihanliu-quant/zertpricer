"""Closed-form building blocks against published reference values."""

import numpy as np
import pytest

from zertpricer.analytic import barrier_price, bs_greeks, bs_price, implied_vol

# --- Black-Scholes: Hull, "Options, Futures and Other Derivatives", ex. 15.6 ---
HULL = dict(S=42.0, K=40.0, T=0.5, r=0.10, q=0.0, sigma=0.20)


@pytest.mark.parametrize("cp, expected", [(1, 4.76), (-1, 0.81)])
def test_bs_hull_example(cp, expected):
    assert bs_price(cp=cp, **HULL) == pytest.approx(expected, abs=5e-3)


def test_put_call_parity_vectorised():
    K = np.linspace(80, 120, 9)
    S, T, r, q, sigma = 100.0, 0.75, 0.04, 0.015, 0.3
    c = bs_price(S, K, T, r, q, sigma, 1)
    p = bs_price(S, K, T, r, q, sigma, -1)
    np.testing.assert_allclose(c - p, S * np.exp(-q * T) - K * np.exp(-r * T), atol=1e-10)


def test_bs_at_expiry_is_intrinsic():
    assert bs_price(105, 100, 0.0, 0.05, 0.0, 0.2, 1) == 5.0
    assert bs_price(95, 100, 0.0, 0.05, 0.0, 0.2, 1) == 0.0


def test_bs_greeks_vs_finite_difference():
    args = dict(S=100.0, K=95.0, T=1.2, r=0.03, q=0.01, sigma=0.22, cp=-1)
    g = bs_greeks(**args)
    h = 1e-4
    up = bs_price(**{**args, "S": 100 + h})
    dn = bs_price(**{**args, "S": 100 - h})
    assert g["delta"] == pytest.approx((up - dn) / (2 * h), rel=1e-5)
    assert g["gamma"] == pytest.approx((up - 2 * bs_price(**args) + dn) / h**2, rel=1e-3)
    assert g["vega"] == pytest.approx(
        (bs_price(**{**args, "sigma": 0.22 + h}) - bs_price(**{**args, "sigma": 0.22 - h}))
        / (2 * h),
        rel=1e-5,
    )
    assert g["theta"] == pytest.approx(
        (bs_price(**{**args, "T": 1.2 - h}) - bs_price(**{**args, "T": 1.2 + h})) / (2 * h),
        rel=1e-5,
    )
    assert g["rho"] == pytest.approx(
        (bs_price(**{**args, "r": 0.03 + h}) - bs_price(**{**args, "r": 0.03 - h})) / (2 * h),
        rel=1e-5,
    )


@pytest.mark.parametrize("sigma", [0.05, 0.2, 0.8])
@pytest.mark.parametrize("cp", [1, -1])
def test_implied_vol_round_trip(sigma, cp):
    S, K, T, r, q = 100.0, 110.0, 0.4, 0.02, 0.0
    p = bs_price(S, K, T, r, q, sigma, cp)
    assert implied_vol(p, S, K, T, r, q, cp) == pytest.approx(sigma, abs=1e-8)


def test_implied_vol_vectorised_and_bounds():
    K = np.array([90.0, 100.0, 110.0])
    p = bs_price(100.0, K, 0.5, 0.01, 0.0, 0.3, 1)
    iv = implied_vol(p, 100.0, K, 0.5, 0.01, 0.0, 1)
    np.testing.assert_allclose(iv, 0.3, atol=1e-8)
    assert np.isnan(implied_vol(0.0, 100.0, 90.0, 0.5, 0.01, 0.0, 1))  # below intrinsic
    assert np.isnan(implied_vol(150.0, 100.0, 90.0, 0.5, 0.01, 0.0, 1))  # above spot


# --- Barriers: Haug, "Option Pricing Formulas" 2nd ed., table 4-13 (sigma=0.25) ---
HAUG = dict(S=100.0, T=0.5, r=0.08, q=0.04, sigma=0.25, rebate=3.0)  # b = r - q = 0.04

HAUG_TABLE = [
    # (cp, direction, knock, H, K, expected)
    (1, "down", "out", 95, 90, 9.0246),
    (1, "down", "out", 95, 100, 6.7924),
    (1, "down", "out", 95, 110, 4.8759),
    (1, "down", "out", 100, 90, 3.0000),
    (1, "down", "out", 100, 100, 3.0000),
    (1, "down", "out", 100, 110, 3.0000),
    (1, "up", "out", 105, 90, 2.6789),
    (1, "up", "out", 105, 100, 2.3580),
    (1, "up", "out", 105, 110, 2.3453),
    (1, "down", "in", 95, 90, 7.7627),
    (1, "down", "in", 95, 100, 4.0109),
    (1, "down", "in", 95, 110, 2.0576),
    (1, "up", "in", 105, 90, 14.1112),
    (1, "up", "in", 105, 100, 8.4482),
    (1, "up", "in", 105, 110, 4.5910),
    (-1, "down", "out", 95, 90, 2.2798),
    (-1, "down", "out", 95, 100, 2.2947),
    (-1, "down", "out", 95, 110, 2.6252),
    (-1, "up", "out", 105, 90, 3.7760),
    (-1, "up", "out", 105, 100, 5.4932),
    (-1, "up", "out", 105, 110, 7.5187),
    (-1, "down", "in", 95, 90, 2.9586),
    (-1, "down", "in", 95, 100, 6.5677),
    (-1, "down", "in", 95, 110, 11.9752),
    (-1, "up", "in", 105, 90, 1.4653),
    (-1, "up", "in", 105, 100, 3.3721),
    (-1, "up", "in", 105, 110, 7.0846),
]


@pytest.mark.parametrize("cp, direction, knock, H, K, expected", HAUG_TABLE)
def test_barrier_haug_table(cp, direction, knock, H, K, expected):
    v = barrier_price(K=K, H=H, cp=cp, direction=direction, knock=knock, **HAUG)
    assert v == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize("cp", [1, -1])
@pytest.mark.parametrize("direction, H", [("down", 92.0), ("up", 112.0)])
@pytest.mark.parametrize("K", [85.0, 100.0, 118.0])
def test_in_out_parity(cp, direction, H, K):
    kw = dict(S=100.0, K=K, H=H, T=0.9, r=0.03, q=0.01, sigma=0.3, cp=cp)
    total = barrier_price(direction=direction, knock="in", **kw) + barrier_price(
        direction=direction, knock="out", **kw
    )
    assert total == pytest.approx(bs_price(100.0, K, 0.9, 0.03, 0.01, 0.3, cp), abs=1e-10)


def test_barrier_breached_and_expired():
    kw = dict(K=100.0, H=95.0, r=0.03, q=0.0, sigma=0.2, cp=1, direction="down")
    assert barrier_price(S=94.0, T=0.5, knock="out", rebate=2.0, **kw) == 2.0
    assert barrier_price(S=94.0, T=0.5, knock="in", **kw) == pytest.approx(
        bs_price(94.0, 100.0, 0.5, 0.03, 0.0, 0.2, 1)
    )
    assert barrier_price(S=108.0, T=0.0, knock="out", **kw) == 8.0
    assert barrier_price(S=108.0, T=0.0, knock="in", **kw) == 0.0


def test_barrier_vectorised_matches_scalar():
    K = np.array([90.0, 100.0, 110.0])
    vec = barrier_price(K=K, H=95.0, cp=1, direction="down", knock="out", **HAUG)
    scal = [barrier_price(K=k, H=95.0, cp=1, direction="down", knock="out", **HAUG) for k in K]
    np.testing.assert_allclose(vec, scal)
