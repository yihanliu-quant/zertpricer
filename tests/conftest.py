from datetime import date

import pytest

from zertpricer import FlatVol, Market, MonteCarloEngine

VAL_DATE = date(2026, 9, 18)
EXPIRY_6M = date(2027, 3, 19)


@pytest.fixture
def mkt() -> Market:
    return Market(VAL_DATE, spot=18000.0, rate=0.03, div_yield=0.0, vol=FlatVol(0.18))


@pytest.fixture
def mkt_div() -> Market:
    return Market(VAL_DATE, spot=100.0, rate=0.05, div_yield=0.02, vol=FlatVol(0.25))


@pytest.fixture(scope="session")
def mc() -> MonteCarloEngine:
    return MonteCarloEngine(n_paths=200_000, seed=7)


def assert_within_se(mc_result, reference, n_se=3.0):
    assert mc_result.std_err is not None
    assert abs(mc_result.pv - reference) < n_se * mc_result.std_err, (
        f"mc={mc_result.pv:.6f} ref={reference:.6f} se={mc_result.std_err:.6f}"
    )
