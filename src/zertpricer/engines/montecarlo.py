"""Monte Carlo engine under Black-Scholes dynamics.

Used to cross-validate closed forms (barrier products) and to price
path-dependent payoffs without one (Faktor-Zertifikate over a horizon).
Vol is taken from the surface at the instrument's reference strike so
results are directly comparable with :class:`AnalyticEngine`.
"""

from __future__ import annotations

import numpy as np

from ..analytic import bgk_shift
from ..instruments import (
    BonusCertificate,
    DiscountCertificate,
    FactorCertificate,
    KnockOut,
    Warrant,
)
from ..market import Market
from .base import NotSupported, PricingEngine, PricingResult

TRADING_DAYS = 252


def simulate_gbm(
    S0: float,
    r: float,
    q: float,
    sigma: float,
    T: float,
    n_steps: int,
    n_paths: int,
    rng: np.random.Generator,
    antithetic: bool = True,
) -> np.ndarray:
    """Log-Euler GBM paths, shape (n_paths, n_steps + 1), column 0 = S0."""
    dt = T / n_steps
    half = (n_paths + 1) // 2 if antithetic else n_paths
    z = rng.standard_normal((half, n_steps))
    if antithetic:
        z = np.concatenate([z, -z], axis=0)[:n_paths]
    drift = (r - q - 0.5 * sigma**2) * dt
    incr = drift + sigma * np.sqrt(dt) * z
    log_paths = np.cumsum(incr, axis=1)
    paths = np.empty((n_paths, n_steps + 1))
    paths[:, 0] = S0
    paths[:, 1:] = S0 * np.exp(log_paths)
    return paths


class MonteCarloEngine(PricingEngine):
    name = "mc"

    def __init__(
        self,
        n_paths: int = 100_000,
        steps_per_year: int = TRADING_DAYS,
        seed: int = 42,
        antithetic: bool = True,
        barrier_correction: bool = True,
    ):
        self.n_paths = n_paths
        self.steps_per_year = steps_per_year
        self.seed = seed
        self.antithetic = antithetic
        self.barrier_correction = barrier_correction

    # deterministic per call -> common random numbers for bump greeks
    def _rng(self) -> np.random.Generator:
        return np.random.default_rng(self.seed)

    def _paths(self, mkt: Market, T: float, sigma: float, n_steps: int | None = None):
        if n_steps is None:
            n_steps = max(int(np.ceil(T * self.steps_per_year)), 1)
        paths = simulate_gbm(
            mkt.spot,
            mkt.rate,
            mkt.div_yield,
            sigma,
            T,
            n_steps,
            self.n_paths,
            self._rng(),
            self.antithetic,
        )
        return paths, T / n_steps

    @staticmethod
    def _result(payoffs: np.ndarray, df: float, ratio: float, **details) -> PricingResult:
        disc = payoffs * df * ratio
        pv = float(disc.mean())
        se = float(disc.std(ddof=1) / np.sqrt(len(disc)))
        return PricingResult(pv=pv, std_err=se, details=details)


def _require_expiry(inst, mkt) -> float:
    T = mkt.tau(getattr(inst, "expiry", None))
    if T is None:
        raise NotSupported("Monte Carlo needs a finite expiry (open-end product)")
    return T


@MonteCarloEngine.handles(Warrant)
def _warrant(engine: MonteCarloEngine, inst: Warrant, mkt: Market) -> PricingResult:
    T = _require_expiry(inst, mkt)
    if T == 0:
        return PricingResult(pv=max(inst.cp * (mkt.spot - inst.strike), 0.0) * inst.ratio)
    sigma = float(mkt.vol_at(inst.strike, T))
    paths, _ = engine._paths(mkt, T, sigma, n_steps=1)  # terminal value only
    payoff = np.maximum(inst.cp * (paths[:, -1] - inst.strike), 0.0)
    return engine._result(payoff, float(mkt.discount(T)), inst.ratio, sigma=sigma)


@MonteCarloEngine.handles(DiscountCertificate)
def _discount(engine, inst: DiscountCertificate, mkt: Market) -> PricingResult:
    T = _require_expiry(inst, mkt)
    if T == 0:
        return PricingResult(pv=min(mkt.spot, inst.cap) * inst.ratio)
    sigma = float(mkt.vol_at(inst.cap, T))
    paths, _ = engine._paths(mkt, T, sigma, n_steps=1)
    payoff = np.minimum(paths[:, -1], inst.cap)
    return engine._result(payoff, float(mkt.discount(T)), inst.ratio, sigma=sigma)


@MonteCarloEngine.handles(BonusCertificate)
def _bonus(engine, inst: BonusCertificate, mkt: Market) -> PricingResult:
    T = _require_expiry(inst, mkt)
    sigma = float(mkt.vol_at(inst.bonus_level, T))
    if T == 0:
        ST = mkt.spot
        v = ST if ST <= inst.barrier else max(ST, inst.bonus_level)
        return PricingResult(pv=min(v, inst.cap or np.inf) * inst.ratio)
    paths, dt = engine._paths(mkt, T, sigma)
    H = bgk_shift(inst.barrier, sigma, dt, "down") if engine.barrier_correction else inst.barrier
    hit = (paths[:, 1:].min(axis=1) <= H) | (mkt.spot <= inst.barrier)
    ST = paths[:, -1]
    payoff = np.where(hit, ST, np.maximum(ST, inst.bonus_level))
    if inst.cap is not None:
        payoff = np.minimum(payoff, inst.cap)
    return engine._result(
        payoff, float(mkt.discount(T)), inst.ratio, sigma=sigma, hit_prob=float(hit.mean())
    )


def bridge_touch_probability(s0, s1, level, sigma, dt, direction):
    """P(a GBM path touches ``level`` between two observed points s0 -> s1) (Brownian bridge)."""
    s0, s1 = np.asarray(s0, float), np.asarray(s1, float)
    if direction == "down":
        crossed = (s0 <= level) | (s1 <= level)
    else:
        crossed = (s0 >= level) | (s1 >= level)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.exp(-2.0 * np.log(s0 / level) * np.log(s1 / level) / (sigma**2 * dt))
    return np.where(crossed, 1.0, np.clip(p, 0.0, 1.0))


@MonteCarloEngine.handles(KnockOut)
def _knockout(engine, inst: KnockOut, mkt: Market) -> PricingResult:
    T = _require_expiry(inst, mkt)
    cp = inst.cp
    sigma = float(mkt.vol_at(inst.strike, T))
    direction = "down" if cp > 0 else "up"
    if T == 0:
        return PricingResult(pv=max(cp * (mkt.spot - inst.strike), 0.0) * inst.ratio)
    if inst.barrier_monitoring == "close":
        return _close_monitored_knockout(engine, inst, mkt, T, sigma, direction)
    r = mkt.rate
    paths, dt = engine._paths(mkt, T, sigma)
    H = bgk_shift(inst.barrier, sigma, dt, direction) if engine.barrier_correction else inst.barrier
    crossed = (paths[:, 1:] <= H) if cp > 0 else (paths[:, 1:] >= H)
    hit = crossed.any(axis=1)
    first = np.argmax(crossed, axis=1) + 1  # step index of first hit
    t_hit = first * dt
    payoff_alive = np.maximum(cp * (paths[:, -1] - inst.strike), 0.0) * np.exp(-r * T)
    payoff_hit = inst.knockout_rebate * np.exp(-r * t_hit)
    disc_payoff = np.where(hit, payoff_hit, payoff_alive)
    return engine._result(disc_payoff, 1.0, inst.ratio, sigma=sigma, hit_prob=float(hit.mean()))


def _close_monitored_knockout(
    engine, inst: KnockOut, mkt: Market, T, sigma, direction
) -> PricingResult:
    """Close-monitored Mini-Future: Stop-Loss observed at daily closes only; an intraday touch of
    the strike (probability from a Brownian bridge between closes) is a total loss.
    Residual value on a close beyond the Stop-Loss = |close - strike|
    (Auflösungskurs - Basispreis).
    """
    return daily_close_knockout(
        engine, mkt, T, sigma, inst.cp, inst.strike, inst.barrier, inst.ratio, direction
    )


def daily_close_knockout(engine, mkt, T, sigma, cp, K, H, ratio, direction) -> PricingResult:
    """Daily-close Stop-Loss at ``H`` (None = no Stop-Loss) with Brownian-bridge strike touch.

    With ``H=None`` this is a continuously monitored Turbo (barrier == strike) simulated on a
    daily grid, which must reproduce the Reiner-Rubinstein price - the validation of the bridge.
    """
    r = mkt.rate
    n_steps = max(int(round(T * TRADING_DAYS)), 1)
    paths, dt = engine._paths(mkt, T, sigma, n_steps=n_steps)
    rng = np.random.default_rng(engine.seed + 1)
    u = rng.uniform(size=(paths.shape[0], n_steps))
    p_touch = bridge_touch_probability(paths[:, :-1], paths[:, 1:], K, sigma, dt, direction)
    touched = u < p_touch  # strike hit intraday during step i -> total loss
    closes = paths[:, 1:]
    if H is None:
        stopped = np.zeros_like(touched)
    else:
        stopped = (closes <= H) if cp > 0 else (closes >= H)  # Stop-Loss at the close
    ended = touched | stopped
    hit = ended.any(axis=1)
    first = np.argmax(ended, axis=1)
    idx = np.arange(len(closes))
    t_hit = (first + 1) * dt
    close_at = closes[idx, first]
    residual = np.where(touched[idx, first], 0.0, np.maximum(cp * (close_at - K), 0.0))
    payoff_alive = np.maximum(cp * (paths[:, -1] - K), 0.0) * np.exp(-r * T)
    disc_payoff = np.where(hit, residual * np.exp(-r * t_hit), payoff_alive)
    return engine._result(
        disc_payoff,
        1.0,
        ratio,
        sigma=sigma,
        hit_prob=float(hit.mean()),
        strike_touch_prob=float((hit & touched[idx, first]).mean()),
    )


@MonteCarloEngine.handles(FactorCertificate)
def _factor(engine, inst: FactorCertificate, mkt: Market) -> PricingResult:
    """Distribution of the certificate value after ``horizon_days`` daily resets.

    Reports the risk-neutral expectation and, in ``details``, the median and
    the fraction of paths below the start value, which makes the volatility
    drag visible. Horizon is taken from ``engine.factor_horizon_days`` (default 252).
    """
    from ..lifecycle import factor_path

    horizon = getattr(engine, "factor_horizon_days", TRADING_DAYS)
    T = horizon / TRADING_DAYS
    sigma = float(mkt.vol_at(mkt.spot, T))
    paths, dt = engine._paths(mkt, T, sigma, n_steps=horizon)
    rets = paths[:, 1:] / paths[:, :-1] - 1.0
    values = factor_path(inst, rets, ref_rate=mkt.rate, dt=dt)
    terminal = values[:, -1]
    underlying_ret = paths[:, -1] / mkt.spot - 1.0
    naive = inst.last_value * (1 + inst.sign * inst.factor * underlying_ret)
    res = engine._result(terminal, float(mkt.discount(T)), 1.0, sigma=sigma)
    res.details.update(
        median=float(np.median(terminal)),
        prob_loss=float((terminal < inst.last_value).mean()),
        mean_naive_leverage=float(naive.mean()),
        horizon_days=horizon,
    )
    return res
