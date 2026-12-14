"""Vol surfaces, bump-and-revalue greeks, lifecycle, and batch pricing."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from conftest import EXPIRY_6M, VAL_DATE
from zertpricer import (
    AnalyticEngine,
    BonusCertificate,
    DiscountCertificate,
    FactorCertificate,
    FlatVol,
    KnockOut,
    Market,
    MonteCarloEngine,
    SVIParams,
    SVISurface,
    TotalVarianceSurface,
    Warrant,
    bump_greeks,
    fit_svi,
    price,
    price_book,
)
from zertpricer.lifecycle import (
    adjust_stop_loss,
    check_knockout,
    factor_daily_close,
    factor_path,
    financing_cost_per_day,
    roll_knockout,
    volatility_drag,
)

# --------------------------------------------------------------------------
# Vol surfaces
# --------------------------------------------------------------------------
K_GRID = np.array([-0.3, -0.15, 0.0, 0.15, 0.3])
SMILE_3M = np.array([0.32, 0.25, 0.20, 0.19, 0.21])
SMILE_1Y = np.array([0.28, 0.24, 0.21, 0.20, 0.21])


@pytest.fixture
def spline_surface():
    return TotalVarianceSurface([0.25, 1.0], [K_GRID, K_GRID], [SMILE_3M, SMILE_1Y])


def test_spline_reproduces_nodes(spline_surface):
    np.testing.assert_allclose(spline_surface.vol(K_GRID, 0.25), SMILE_3M, atol=1e-12)
    np.testing.assert_allclose(spline_surface.vol(K_GRID, 1.0), SMILE_1Y, atol=1e-12)


def test_spline_time_interpolation_is_linear_in_total_variance(spline_surface):
    k = 0.05
    w1 = spline_surface.total_variance(k, 0.25)
    w2 = spline_surface.total_variance(k, 1.0)
    w_mid = spline_surface.total_variance(k, 0.625)
    assert w_mid == pytest.approx(0.5 * (w1 + w2))


def test_spline_extrapolation_flat_in_vol(spline_surface):
    assert spline_surface.vol(1.5, 0.25) == pytest.approx(SMILE_3M[-1])  # beyond strike range
    assert spline_surface.vol(0.0, 0.05) == pytest.approx(SMILE_3M[2])  # before first expiry
    assert spline_surface.vol(0.0, 3.0) == pytest.approx(SMILE_1Y[2])  # after last expiry


def test_spline_skew_is_monotone_on_put_side(spline_surface):
    ks = np.linspace(-0.3, 0.0, 20)
    v = spline_surface.vol(ks, 0.5)
    assert np.all(np.diff(v) <= 1e-9)


def test_svi_fit_recovers_parameters():
    true = SVIParams(a=0.02, b=0.4, rho=-0.4, m=0.05, sigma=0.2)
    k = np.linspace(-0.5, 0.5, 41)
    fitted = fit_svi(k, true.w(k))
    np.testing.assert_allclose(fitted.w(k), true.w(k), atol=1e-6)


def test_svi_surface_and_market_lookup():
    surf = SVISurface(
        {0.5: SVIParams(0.01, 0.3, -0.3, 0.0, 0.2), 1.0: SVIParams(0.03, 0.3, -0.3, 0.0, 0.25)}
    )
    mkt = Market(VAL_DATE, spot=100.0, rate=0.02, vol=surf)
    T = 0.5
    F = mkt.forward(T)
    assert mkt.vol_at(F, T) == pytest.approx(surf.vol(0.0, T))
    assert mkt.vol_at(80.0, T) > mkt.vol_at(120.0, T)  # negative skew


def test_svi_validation():
    with pytest.raises(ValueError):
        SVIParams(a=-1.0, b=0.1, rho=0.0, m=0.0, sigma=0.1)
    with pytest.raises(ValueError):
        SVIParams(a=0.1, b=0.1, rho=1.0, m=0.0, sigma=0.1)


def test_smile_changes_warrant_prices_consistently(spline_surface):
    mkt = Market(VAL_DATE, spot=100.0, rate=0.0, vol=spline_surface)
    T = mkt.tau(EXPIRY_6M)
    put = Warrant("X", "put", 85.0, EXPIRY_6M, ratio=1.0)
    call = Warrant("X", "call", 115.0, EXPIRY_6M, ratio=1.0)
    assert price(put, mkt).details["sigma"] > price(call, mkt).details["sigma"]
    assert price(put, mkt).details["sigma"] == pytest.approx(float(mkt.vol_at(85.0, T)))


# --------------------------------------------------------------------------
# Greeks: analytic vs bump-and-revalue, analytic vs MC
# --------------------------------------------------------------------------
def test_warrant_bump_matches_analytic_greeks(mkt):
    w = Warrant("DAX", "call", 18000, EXPIRY_6M, ratio=0.01)
    ana = price(w, mkt).greeks
    num = bump_greeks(w, mkt, AnalyticEngine(), spot_rel=1e-3, vol_abs=1e-4, rate_abs=1e-5)
    for g, tol in [("delta", 1e-5), ("gamma", 1e-3), ("vega", 1e-5), ("rho", 1e-5)]:
        assert num[g] == pytest.approx(ana[g], rel=tol), g
    # theta: 1-day forward difference vs instantaneous derivative
    assert num["theta"] == pytest.approx(ana["theta"], rel=5e-3)


def test_mc_bump_greeks_use_common_random_numbers(mkt):
    w = Warrant("DAX", "call", 18000, EXPIRY_6M, ratio=0.01)
    eng = MonteCarloEngine(n_paths=100_000, seed=5)
    num = bump_greeks(w, mkt, eng)
    ana = price(w, mkt).greeks
    assert num["delta"] == pytest.approx(ana["delta"], rel=0.02)
    assert num["vega"] == pytest.approx(ana["vega"], rel=0.02)


def test_bonus_delta_below_one_above_barrier(mkt):
    b = BonusCertificate("DAX", 19500, 15000, EXPIRY_6M, ratio=0.01)
    g = bump_greeks(b, mkt, AnalyticEngine())
    assert 0.0 < g["delta"] < 0.01  # partial participation because of the DOP
    assert g["vega"] < 0  # long DOP near a barrier is short vol


# --------------------------------------------------------------------------
# Lifecycle
# --------------------------------------------------------------------------
def test_roll_open_end_turbo_call():
    ko = KnockOut("DAX", "call", 16000.0, 16000.0, ratio=0.01, financing_spread=0.02)
    rolled = roll_knockout(ko, ref_rate=0.035, days=1)
    assert rolled.strike == pytest.approx(16000 * (1 + 0.055 / 360))
    assert rolled.barrier == rolled.strike  # Turbo keeps barrier == strike
    assert financing_cost_per_day(ko, 0.035) == pytest.approx(16000 * 0.055 / 360)


def test_roll_open_end_put_negative_carry():
    ko = KnockOut("DAX", "put", 20000.0, 20000.0, ratio=0.01, financing_spread=0.02)
    rolled = roll_knockout(ko, ref_rate=0.01, days=3)  # spread > ref rate -> strike falls
    assert rolled.strike < ko.strike
    assert rolled.strike == pytest.approx(20000 * (1 + (0.01 - 0.02) * 3 / 360))


def test_roll_mini_future_keeps_stop_loss(mkt):
    mini = KnockOut("DAX", "call", 16000.0, 16500.0, ratio=0.01)
    rolled = roll_knockout(mini, 0.03, days=1)
    assert rolled.barrier == 16500.0
    assert rolled.strike > 16000.0
    # a year of daily rolls with the monthly Stop-Loss reset 3% above the financing level
    for _ in range(12):
        for _ in range(30):
            mini = roll_knockout(mini, 0.03)
        mini = adjust_stop_loss(mini, buffer=0.03, round_to=0)
    assert mini.barrier == pytest.approx(round(mini.strike * 1.03))
    assert mini.strike == pytest.approx(16000 * (1 + 0.05 / 360) ** 360)
    # value after rolling for a year is lower (holder paid financing through the strike)
    assert (
        price(mini, mkt).pv < price(KnockOut("DAX", "call", 16000.0, 16500.0, ratio=0.01), mkt).pv
    )


def test_roll_refuses_to_cross_stop_loss():
    mini = KnockOut("DAX", "call", 16490.0, 16500.0, ratio=0.01, financing_spread=0.02)
    with pytest.raises(ValueError, match="Stop-Loss"):
        roll_knockout(mini, ref_rate=0.05, days=10)


def test_roll_only_open_end():
    with pytest.raises(ValueError):
        roll_knockout(KnockOut("DAX", "call", 16000, 16000, EXPIRY_6M), 0.03)
    with pytest.raises(ValueError):
        adjust_stop_loss(KnockOut("DAX", "call", 16000, 16000))


def test_check_knockout():
    call = KnockOut("DAX", "call", 16000, 16500)
    put = KnockOut("DAX", "put", 20000, 19500)
    assert check_knockout(call, low=16450, high=17000)
    assert not check_knockout(call, low=16600, high=17000)
    assert check_knockout(put, low=18000, high=19500)


def test_factor_volatility_drag_round_trip():
    """-10% then +11.1%: underlying flat, 4x product loses 13.3%."""
    cert, naive = volatility_drag([-0.10, 1 / 0.9 - 1], factor=4)
    assert naive == pytest.approx(0.0, abs=1e-12)
    assert cert == pytest.approx(0.6 * (1 + 4 * (1 / 0.9 - 1)) - 1)
    assert cert < -0.13


def test_factor_daily_close_and_path_agree():
    f = FactorCertificate("DAX", 4, "long", 10.0, 18000.0, financing_spread=0.01)
    closes = [18180.0, 17998.2, 18500.0]
    c = f
    for px in closes:
        c = factor_daily_close(c, px, ref_rate=0.03)
    rets = np.array(closes) / np.array([18000.0, *closes[:-1]]) - 1
    path = factor_path(f, rets, ref_rate=0.03)
    assert c.last_value == pytest.approx(path[-1])
    assert c.last_close == 18500.0


def test_factor_path_vectorised_over_paths():
    f = FactorCertificate("DAX", 3, "short", 5.0, 100.0)
    rets = np.array([[0.01, -0.02], [-0.05, 0.05]])
    out = factor_path(f, rets)
    assert out.shape == (2, 2)
    assert out[0, 0] == pytest.approx(5.0 * (1 - 3 * 0.01 - 4 * 0.01 / 252))


# --------------------------------------------------------------------------
# Batch pricing
# --------------------------------------------------------------------------
@pytest.fixture
def book():
    exp2 = date(2027, 12, 17)
    return [
        Warrant("DAX", "call", 18000, EXPIRY_6M, ratio=0.01, isin="DE000W1"),
        Warrant("DAX", "put", 17000, exp2, ratio=0.01, isin="DE000W2"),
        DiscountCertificate("DAX", 18500, EXPIRY_6M, ratio=0.01, isin="DE000D1"),
        BonusCertificate("DAX", 19500, 15000, EXPIRY_6M, ratio=0.01, isin="DE000B1"),
        KnockOut("DAX", "call", 16000, 16000, EXPIRY_6M, ratio=0.01, isin="DE000K1"),
        KnockOut("DAX", "call", 16000, 16500, ratio=0.01, isin="DE000K2"),
        KnockOut("DAX", "put", 20000, 19500, exp2, ratio=0.01, isin="DE000K3"),
        FactorCertificate("DAX", 4, "long", 10.0, 18000, isin="DE000F1"),
    ]


def test_price_book_matches_single_pricing(book, mkt):
    df = price_book(book, mkt)
    assert isinstance(df, pd.DataFrame)
    assert list(df["isin"]) == [i.isin for i in book]
    for row, inst in zip(df.itertuples(), book, strict=True):
        assert row.pv == pytest.approx(price(inst, mkt).pv, rel=1e-12)
    w0 = price(book[0], mkt).greeks
    assert df.loc[0, "delta"] == pytest.approx(w0["delta"])
    assert df.loc[0, "vega"] == pytest.approx(w0["vega"])


def test_price_book_with_mc_engine(book, mkt):
    eng = MonteCarloEngine(n_paths=20_000, seed=1)
    finite = [i for i in book if getattr(i, "expiry", None) is not None]
    df = price_book(finite, mkt, eng)
    assert len(df) == len(finite)
    assert (df["pv"] > 0).all()


def test_price_book_large_is_vectorised(mkt):
    """10k warrants should price in one NumPy call; guard against per-row Python loops."""
    import time

    strikes = np.linspace(14000, 22000, 10_000)
    ws = [Warrant("DAX", "call", float(k), EXPIRY_6M, ratio=0.01) for k in strikes]
    t0 = time.perf_counter()
    df = price_book(ws, mkt)
    elapsed = time.perf_counter() - t0
    assert len(df) == 10_000
    assert elapsed < 2.0
    assert np.all(np.diff(df["pv"]) < 0)  # call price decreasing in strike


def test_flatvol_surface_shape_broadcast():
    fv = FlatVol(0.2)
    assert fv.vol(np.zeros(3), 0.5).shape == (3,)
    assert fv.total_variance(0.0, 2.0) == pytest.approx(0.08)


def test_warrant_implied_vol_round_trip(mkt):
    from zertpricer import warrant_implied_vol

    w = Warrant("DAX", "put", 17000, EXPIRY_6M, ratio=0.01)
    quote = price(w, mkt).pv
    assert warrant_implied_vol(w, mkt, quote) == pytest.approx(0.18, abs=1e-8)
    assert np.isnan(warrant_implied_vol(w, mkt, 1000.0))  # above K e^{-rT} * ratio


def test_price_book_fills_greeks_for_barrier_products(book, mkt):
    df = price_book(book, mkt).set_index("isin")
    assert df.loc[["DE000B1", "DE000K1", "DE000K3"], ["delta", "vega"]].notna().all().all()
    b = bump_greeks(book[3], mkt, AnalyticEngine())
    assert df.loc["DE000B1", "delta"] == pytest.approx(b["delta"])
    assert df.loc["DE000K2", "delta"] == pytest.approx(0.01)  # open-end: intrinsic delta
    assert price_book(book, mkt, greeks="none")["delta"].isna().all()
    bump_df = price_book(book, mkt, greeks="bump")
    assert bump_df.loc[0, "vega"] == pytest.approx(df.loc["DE000W1", "vega"], rel=1e-3)
