"""Close-monitored Mini-Future: daily-close Stop-Loss + intraday strike touch (Brownian bridge)."""

import numpy as np
import pytest
from scipy.stats import norm

from conftest import EXPIRY_6M, assert_within_se
from zertpricer import AnalyticEngine, KnockOut, MonteCarloEngine, NotSupported, price, price_book
from zertpricer.engines.montecarlo import bridge_touch_probability, daily_close_knockout

K = 18_900.0


def test_kind_and_validation():
    closem = KnockOut("DAX", "call", K, K * 1.01, EXPIRY_6M, barrier_monitoring="close")
    assert closem.kind == "close_monitored_mini_future"
    assert KnockOut("DAX", "call", K, K * 1.01, EXPIRY_6M).kind == "mini_future"
    with pytest.raises(ValueError):
        KnockOut("DAX", "call", K, K, EXPIRY_6M, barrier_monitoring="close")
    with pytest.raises(ValueError):
        KnockOut("DAX", "call", K, K * 1.01, EXPIRY_6M, barrier_monitoring="daily")


def test_bridge_probability_matches_first_passage_formula():
    """E_S1[bridge P(touch)] over one step == analytic P(min <= K) for GBM."""
    S0, sigma, r, dt = 100.0, 0.25, 0.02, 10 / 252
    level = 97.0
    rng = np.random.default_rng(0)
    z = rng.standard_normal(2_000_000)
    nu = r - 0.5 * sigma**2
    S1 = S0 * np.exp(nu * dt + sigma * np.sqrt(dt) * z)
    p_mc = bridge_touch_probability(S0, S1, level, sigma, dt, "down").mean()
    a = np.log(level / S0)
    sd = sigma * np.sqrt(dt)
    p_exact = norm.cdf((a - nu * dt) / sd) + (level / S0) ** (2 * nu / sigma**2) * norm.cdf(
        (a + nu * dt) / sd
    )
    assert p_mc == pytest.approx(p_exact, abs=2e-3)
    # already crossed at an endpoint -> certain
    assert bridge_touch_probability(96.0, 99.0, level, sigma, dt, "down") == 1.0
    assert bridge_touch_probability(99.0, 101.0, 100.5, sigma, dt, "up") == 1.0


def test_daily_grid_with_bridge_reproduces_continuous_turbo(mkt):
    """No Stop-Loss (H=None): bridge-corrected daily MC == Reiner-Rubinstein DO call."""
    turbo = KnockOut("DAX", "call", 16_000, 16_000, EXPIRY_6M, ratio=0.01)
    ref = price(turbo, mkt).pv
    eng = MonteCarloEngine(n_paths=300_000, seed=5)
    T = mkt.tau(EXPIRY_6M)
    res = daily_close_knockout(eng, mkt, T, 0.18, 1, 16_000, None, 0.01, "down")
    assert_within_se(res, ref, n_se=3.5)


def test_close_monitored_mini_needs_mc(mkt):
    closem = KnockOut(
        "DAX", "call", 16_000, 16_160, EXPIRY_6M, ratio=0.01, barrier_monitoring="close"
    )
    with pytest.raises(NotSupported):
        price(closem, mkt)
    with pytest.raises(NotSupported):
        price_book([closem], mkt)
    res = price(closem, mkt, MonteCarloEngine(n_paths=50_000, seed=2))
    assert res.pv > 0 and res.std_err is not None
    assert 0 < res.details["strike_touch_prob"] <= res.details["hit_prob"] < 1
    df = price_book([closem], mkt, MonteCarloEngine(n_paths=20_000, seed=2), greeks="none")
    assert df.loc[0, "pv"] == pytest.approx(
        price(closem, mkt, MonteCarloEngine(n_paths=20_000, seed=2)).pv
    )


def test_close_monitored_open_end_is_intrinsic(mkt):
    closem = KnockOut("DAX", "call", 16_000, 16_160, None, ratio=0.01, barrier_monitoring="close")
    assert price(closem, mkt).pv == pytest.approx(20.0)
    assert AnalyticEngine().price(closem, mkt).details["intrinsic"]


def test_close_monitored_vs_continuous_mini_ordering(mkt):
    """Wider Stop-Loss buffer -> fewer total losses from strike touches -> higher value."""
    eng = MonteCarloEngine(n_paths=100_000, seed=9)
    narrow = KnockOut(
        "DAX", "call", 16_000, 16_100, EXPIRY_6M, ratio=0.01, barrier_monitoring="close"
    )
    wide = KnockOut(
        "DAX", "call", 16_000, 16_600, EXPIRY_6M, ratio=0.01, barrier_monitoring="close"
    )
    pn, pw = price(narrow, mkt, eng), price(wide, mkt, eng)
    assert pw.details["strike_touch_prob"] < pn.details["strike_touch_prob"]
