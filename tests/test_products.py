"""Product-level tests: decomposition identities, no-arbitrage bounds, MC cross-checks."""

from datetime import date

import numpy as np
import pytest

from conftest import EXPIRY_6M, VAL_DATE, assert_within_se
from zertpricer import (
    AnalyticEngine,
    BonusCertificate,
    DiscountCertificate,
    FactorCertificate,
    FlatVol,
    KnockOut,
    Market,
    MonteCarloEngine,
    NotSupported,
    Warrant,
    price,
)
from zertpricer.analytic import bs_price

RATIO = 0.01


# --------------------------------------------------------------------------
# Optionsscheine
# --------------------------------------------------------------------------
class TestWarrant:
    def test_ratio_scales_price_and_greeks(self, mkt):
        w1 = Warrant("DAX", "call", 18000, EXPIRY_6M, ratio=1.0)
        w2 = Warrant("DAX", "call", 18000, EXPIRY_6M, ratio=0.1)
        r1, r2 = price(w1, mkt), price(w2, mkt)
        assert r2.pv == pytest.approx(0.1 * r1.pv)
        assert r2.greeks["delta"] == pytest.approx(0.1 * r1.greeks["delta"])

    def test_matches_bs_directly(self, mkt):
        w = Warrant("DAX", "put", 17500, EXPIRY_6M, ratio=RATIO)
        T = mkt.tau(EXPIRY_6M)
        ref = bs_price(18000, 17500, T, 0.03, 0.0, 0.18, -1) * RATIO
        assert price(w, mkt).pv == pytest.approx(ref)

    def test_mc_agrees(self, mkt, mc):
        w = Warrant("DAX", "call", 18500, EXPIRY_6M, ratio=RATIO)
        assert_within_se(price(w, mkt, mc), price(w, mkt).pv)

    def test_expired_warrant_is_intrinsic(self):
        m = Market(date(2027, 3, 19), spot=18400, vol=FlatVol(0.2))
        w = Warrant("DAX", "call", 18000, EXPIRY_6M, ratio=RATIO)
        assert price(w, m).pv == pytest.approx(4.0)

    def test_invalid_terms(self):
        with pytest.raises(ValueError):
            Warrant("DAX", "cll", 18000, EXPIRY_6M)
        with pytest.raises(ValueError):
            Warrant("DAX", "call", -1, EXPIRY_6M)


# --------------------------------------------------------------------------
# Discount-Zertifikate
# --------------------------------------------------------------------------
class TestDiscount:
    def test_two_decompositions_agree(self, mkt_div):
        """e^{-qT} S - Call(cap)  ==  cap e^{-rT} - Put(cap)   (put-call parity)."""
        d = DiscountCertificate("X", cap=105.0, expiry=EXPIRY_6M)
        T = mkt_div.tau(EXPIRY_6M)
        alt = 105.0 * np.exp(-0.05 * T) - bs_price(100.0, 105.0, T, 0.05, 0.02, 0.25, -1)
        assert price(d, mkt_div).pv == pytest.approx(alt, abs=1e-10)

    def test_no_arbitrage_bounds(self, mkt_div):
        d = DiscountCertificate("X", cap=105.0, expiry=EXPIRY_6M)
        T = mkt_div.tau(EXPIRY_6M)
        pv = price(d, mkt_div).pv
        assert pv < 100.0 * np.exp(-0.02 * T)  # cheaper than the (dividend-adjusted) share
        assert pv < 105.0 * np.exp(-0.05 * T)  # cheaper than the discounted cap
        assert pv > 0

    def test_deep_cap_converges_to_underlying(self, mkt_div):
        d = DiscountCertificate("X", cap=1e6, expiry=EXPIRY_6M)
        T = mkt_div.tau(EXPIRY_6M)
        assert price(d, mkt_div).pv == pytest.approx(100.0 * np.exp(-0.02 * T), rel=1e-8)

    def test_discount_greeks_vs_bump(self, mkt_div):
        from zertpricer import bump_greeks

        d = DiscountCertificate("X", cap=102.0, expiry=EXPIRY_6M)
        ana = price(d, mkt_div).greeks
        num = bump_greeks(d, mkt_div, AnalyticEngine(), spot_rel=1e-3, vol_abs=1e-4, rate_abs=1e-5)
        assert num["delta"] == pytest.approx(ana["delta"], rel=1e-4)
        assert num["gamma"] == pytest.approx(ana["gamma"], rel=1e-2)
        assert num["vega"] == pytest.approx(ana["vega"], rel=1e-4)
        assert num["rho"] == pytest.approx(ana["rho"], rel=1e-4)

    def test_mc_agrees(self, mkt, mc):
        d = DiscountCertificate("DAX", cap=18500, expiry=EXPIRY_6M, ratio=RATIO)
        assert_within_se(price(d, mkt, mc), price(d, mkt).pv)


# --------------------------------------------------------------------------
# Bonus-Zertifikate
# --------------------------------------------------------------------------
class TestBonus:
    def test_mc_cross_check(self, mkt, mc):
        b = BonusCertificate("DAX", bonus_level=19500, barrier=15000, expiry=EXPIRY_6M, ratio=RATIO)
        assert_within_se(price(b, mkt, mc), price(b, mkt).pv)

    def test_capped_mc_cross_check(self, mkt, mc):
        b = BonusCertificate("DAX", 19500, 15000, EXPIRY_6M, ratio=RATIO, cap=20000)
        assert_within_se(price(b, mkt, mc), price(b, mkt).pv)

    def test_cap_reduces_value(self, mkt):
        b = BonusCertificate("DAX", 19500, 15000, EXPIRY_6M, ratio=RATIO)
        cb = BonusCertificate("DAX", 19500, 15000, EXPIRY_6M, ratio=RATIO, cap=20000)
        assert price(cb, mkt).pv < price(b, mkt).pv

    def test_lower_barrier_more_valuable(self, mkt):
        hi = BonusCertificate("DAX", 19500, 16000, EXPIRY_6M, ratio=RATIO)
        lo = BonusCertificate("DAX", 19500, 14000, EXPIRY_6M, ratio=RATIO)
        assert price(lo, mkt).pv > price(hi, mkt).pv

    def test_barrier_touched_becomes_tracker(self, mkt):
        m = mkt.bump(spot_mult=14000 / 18000)
        b = BonusCertificate("DAX", 19500, 15000, EXPIRY_6M, ratio=RATIO)
        assert price(b, m).pv == pytest.approx(140.0)
        assert price(b, m).details["barrier_hit"]

    def test_bonus_above_zero_strike_and_below_bonus_pv(self, mkt):
        b = BonusCertificate("DAX", 19500, 15000, EXPIRY_6M, ratio=RATIO)
        T = mkt.tau(EXPIRY_6M)
        pv = price(b, mkt).pv
        assert pv > 180.0  # worth more than the underlying
        assert pv < 195.0 * np.exp(-0.03 * T) + bs_price(18000, 19500, T, 0.03, 0, 0.18, 1) * RATIO

    def test_invalid_terms(self):
        with pytest.raises(ValueError):
            BonusCertificate("DAX", 19500, 19600, EXPIRY_6M)
        with pytest.raises(ValueError):
            BonusCertificate("DAX", 19500, 15000, EXPIRY_6M, cap=19000)


# --------------------------------------------------------------------------
# Knock-Outs
# --------------------------------------------------------------------------
class TestKnockOut:
    def test_kind_detection(self):
        assert KnockOut("DAX", "call", 16000, 16000, EXPIRY_6M).kind == "turbo"
        assert KnockOut("DAX", "call", 16000, 16000).kind == "open_end_turbo"
        assert KnockOut("DAX", "call", 16000, 16500).kind == "mini_future"
        with pytest.raises(ValueError):
            KnockOut("DAX", "call", 16000, 15500)  # call barrier below strike
        with pytest.raises(ValueError):
            KnockOut("DAX", "put", 20000, 20500)

    def test_turbo_with_expiry_mc(self, mkt, mc):
        ko = KnockOut("DAX", "call", 16000, 16000, EXPIRY_6M, ratio=RATIO)
        assert_within_se(price(ko, mkt, mc), price(ko, mkt).pv)

    def test_mini_future_call_mc(self, mkt, mc):
        ko = KnockOut("DAX", "call", 16000, 16500, EXPIRY_6M, ratio=RATIO)
        assert ko.knockout_rebate == 500
        assert_within_se(price(ko, mkt, mc), price(ko, mkt).pv)

    def test_mini_future_put_mc(self, mkt, mc):
        ko = KnockOut("DAX", "put", 20000, 19500, EXPIRY_6M, ratio=RATIO)
        assert_within_se(price(ko, mkt, mc), price(ko, mkt).pv)

    def test_turbo_price_near_intrinsic_low_vega(self, mkt):
        """The defining feature of a Turbo: price ~ intrinsic and almost no vol sensitivity."""
        from zertpricer import bump_greeks

        ko = KnockOut("DAX", "call", 16000, 16000, EXPIRY_6M, ratio=RATIO)
        w = Warrant("DAX", "call", 16000, EXPIRY_6M, ratio=RATIO)
        g_ko = bump_greeks(ko, mkt, AnalyticEngine())
        g_w = bump_greeks(w, mkt, AnalyticEngine())
        assert abs(g_ko["vega"]) < 0.25 * abs(g_w["vega"])
        assert g_ko["delta"] == pytest.approx(RATIO, rel=0.05)
        assert 20.0 < price(ko, mkt).pv < 23.0

    def test_open_end_is_intrinsic(self, mkt):
        ko = KnockOut("DAX", "call", 16000, 16000, ratio=RATIO)
        assert price(ko, mkt).pv == pytest.approx(20.0)
        put = KnockOut("DAX", "put", 20000, 20000, ratio=RATIO)
        assert price(put, mkt).pv == pytest.approx(20.0)

    def test_knocked_out_pays_rebate(self, mkt):
        m = mkt.bump(spot_mult=15900 / 18000)
        turbo = KnockOut("DAX", "call", 16000, 16000, EXPIRY_6M, ratio=RATIO)
        mini = KnockOut("DAX", "call", 16000, 16500, EXPIRY_6M, ratio=RATIO)
        assert price(turbo, m).pv == 0.0
        assert price(mini, m).pv == pytest.approx(5.0)
        assert price(KnockOut("DAX", "call", 16000, 16500, ratio=RATIO), m).pv == pytest.approx(5.0)

    def test_open_end_not_supported_by_mc(self, mkt, mc):
        with pytest.raises(NotSupported):
            price(KnockOut("DAX", "call", 16000, 16000, ratio=RATIO), mkt, mc)


# --------------------------------------------------------------------------
# Faktor-Zertifikate
# --------------------------------------------------------------------------
class TestFactor:
    def test_intraday_value(self, mkt):
        f = FactorCertificate("DAX", factor=4, direction="long", last_value=10.0, last_close=18000)
        assert price(f, mkt.bump(spot_mult=1.02)).pv == pytest.approx(10.8)
        s = FactorCertificate("DAX", factor=4, direction="short", last_value=10.0, last_close=18000)
        assert price(s, mkt.bump(spot_mult=1.02)).pv == pytest.approx(9.2)

    def test_intraday_reset_caps_loss(self, mkt):
        f = FactorCertificate("DAX", 4, "long", 10.0, 18000, reset_threshold=0.5)
        # -15% day: without reset the value would be negative; reset at -12.5% leaves 5.0
        r = price(f, mkt.bump(spot_mult=0.85))
        assert r.details["intraday_reset"]
        assert 0.0 < r.pv < 5.0

    def test_mc_shows_volatility_drag(self, mkt):
        eng = MonteCarloEngine(n_paths=50_000, seed=3)
        f = FactorCertificate("DAX", 4, "long", 10.0, 18000)
        r = price(f, mkt, eng)
        assert r.details["median"] < r.pv  # right-skewed: median below mean
        assert r.details["prob_loss"] > 0.5  # most paths lose money on a 4x product


# --------------------------------------------------------------------------
# Engine plumbing
# --------------------------------------------------------------------------
def test_unknown_instrument_raises(mkt):
    from zertpricer import Instrument

    class Exotic(Instrument):
        pass

    with pytest.raises(NotSupported):
        AnalyticEngine().price(Exotic("DAX"), mkt)


def test_mc_is_deterministic(mkt):
    w = Warrant("DAX", "call", 18000, EXPIRY_6M)
    e = MonteCarloEngine(n_paths=10_000, seed=11)
    assert price(w, mkt, e).pv == price(w, mkt, e).pv


def test_market_tau():
    m = Market(VAL_DATE, spot=1.0)
    assert m.tau(EXPIRY_6M) == pytest.approx(182 / 365)
    assert m.tau(None) is None
    assert m.tau(date(2020, 1, 1)) == 0.0
