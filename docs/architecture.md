# zertpricer Architecture

zertpricer is a pricing library for German retail structured products (Optionsscheine /
Zertifikate). This document explains how the code is organised, why it is organised this way,
how data flows between the layers, and how to extend it.

---

## 1. Design principle

The whole library follows one rule: **what a product is (Instrument) is kept separate from how
its price is computed (Engine).**

```
┌──────────────┐     ┌──────────────┐     ┌──────────────────┐
│  Instrument  │  +  │    Market    │ ──▶ │  PricingEngine   │ ──▶ PricingResult
│ (terms only) │     │  (snapshot)  │     │ (pricing method) │     (pv, greeks, ...)
└──────────────┘     └──────────────┘     └──────────────────┘
```

- **Instrument**: pure data, no maths. It mirrors the *Endgültige Bedingungen* (final terms) of
  the issue documents: Basispreis, Barriere, Bezugsverhältnis, expiry, ... It can be loaded from
  a database, Excel or a trading system and serialised back.
- **Market**: a snapshot at one point in time: spot, rate, dividend yield, vol surface,
  valuation date.
- **PricingEngine**: one pricing method (closed form, Monte Carlo, ...). The same product can be
  priced with different engines to check them against each other.

This matches how trading systems (e.g. Front Arena) separate the instrument table from the
valuation module: traders switch the pricing model in configuration without changing the product
definition.

---

## 2. Directory layout

```
zertpricer/
├── pyproject.toml                 packaging, dependencies, pytest / ruff config
├── .github/workflows/ci.yml       CI: Ubuntu + Windows × Python 3.10 / 3.12 / 3.13
├── src/zertpricer/
│   ├── __init__.py                public API: price(), price_book(), products, engines, surfaces
│   ├── instruments.py             ① product object model (frozen dataclasses)
│   ├── market.py                  ② Market snapshot + bump()
│   ├── vol/surface.py             ③ vol surfaces: FlatVol / TotalVarianceSurface / SVISurface
│   ├── analytic.py                ④ formula layer: BSM, implied vol, Reiner-Rubinstein barriers
│   ├── engines/
│   │   ├── base.py                ⑤ PricingEngine base class + handler registry + PricingResult
│   │   ├── analytic_engine.py     ⑥ analytic engine: one handler per product
│   │   └── montecarlo.py          ⑦ MC engine: GBM paths, barrier correction, Brownian bridge
│   ├── greeks.py                  ⑧ bump-and-revalue greeks (works with any engine)
│   ├── batch.py                   ⑨ book-level vectorised pricing → pandas DataFrame
│   └── lifecycle.py               ⑩ daily lifecycle: KO roll, stop-loss reset, Faktor daily reset
├── tests/                         116 tests
├── examples/
│   ├── demo.py                    end-to-end demo on a synthetic book
│   └── pricing_case_study.py      case study on synthetic quotes from a known surface
└── docs/                          this document + product guide
```

The numbers ①–⑩ follow the dependency order: higher layers only depend on lower ones, and there
are no circular dependencies.

---

## 3. Modules

### ① `instruments.py`: product object model

All products inherit from `Instrument` (only two fields, `underlying` and `isin`) and use
`@dataclass(frozen=True)`:

| Class | Key fields | Validation (`__post_init__`) |
|---|---|---|
| `Warrant` | `option_type, strike, expiry, ratio` | strike, ratio > 0 |
| `DiscountCertificate` | `cap, expiry, ratio` | cap > 0 |
| `BonusCertificate` | `bonus_level, barrier, expiry, ratio, cap=None` | 0 < barrier < bonus_level; cap ≥ bonus_level |
| `KnockOut` | `option_type, strike, barrier, expiry=None, ratio, financing_spread, barrier_monitoring` | call: barrier ≥ strike, put: barrier ≤ strike; `"close"` monitoring requires barrier ≠ strike |
| `FactorCertificate` | `factor, direction, last_value, last_close, financing_spread, reset_threshold` | factor ≥ 1 |

**Why frozen?** Terms do not change once a product is issued. When something does need to change
(e.g. the daily strike adjustment), `dataclasses.replace()` creates a new object and the old one
is kept, which gives a natural audit trail.

`KnockOut` uses a derived property to tell sub-types apart instead of separate classes:

```python
@property
def kind(self):
    if self.barrier == self.strike:
        return "open_end_turbo" if self.is_open_end else "turbo"
    return "close_monitored_mini_future" if self.barrier_monitoring == "close" else "mini_future"
```

This lets batch pricing treat all Knock-Outs as one vectorised group.

### ② `market.py`: market snapshot

```python
@dataclass(frozen=True)
class Market:
    valuation_date: date
    spot: float
    rate: float = 0.0        # continuous, flat
    div_yield: float = 0.0   # continuous dividend yield, flat
    vol: VolSurface = FlatVol(0.2)
```

Three kinds of methods:
- **Time**: `tau(expiry)` → ACT/365 year fraction; returns `None` for open-end products
- **Curves**: `discount(T)`, `forward(T)`, `vol_at(strike, T)` (converts the absolute strike to
  log-forward moneyness and looks it up on the surface)
- **Scenarios**: `bump(spot_mult=, vol_shift=, rate_shift=, days=)` returns a new Market, used
  for greeks and scenario analysis

### ③ `vol/surface.py`: volatility surfaces

Common interface `VolSurface.total_variance(k, T)` with `k = ln(K/F(T))` and `w = σ²T`.

| Implementation | Strike direction | Expiry direction |
|---|---|---|
| `FlatVol` | constant | constant |
| `TotalVarianceSurface` | one natural cubic spline in total variance per expiry; flat vol extrapolation outside the strike range | linear interpolation of total variance at fixed k; constant-vol extrapolation before the first and after the last expiry |
| `SVISurface` | Gatheral raw SVI: `w(k) = a + b(ρ(k−m) + √((k−m)²+σ²))` | as above |

`fit_svi(k, w)` uses `scipy.optimize.least_squares` with bounds (b ≥ 0, |ρ| < 1, σ > 0).

`ShiftedVol(base, shift)` shifts any surface in parallel and is used for vega bumps.

**Why interpolate in total variance?** Total variance increasing in T at fixed k is a necessary
condition for no calendar arbitrage. Linear interpolation in w preserves it; interpolating
directly in vol does not.

### ④ `analytic.py`: formula layer

Fully vectorised with NumPy. Inputs can be scalars or arrays (via `np.broadcast_arrays`), and
outputs have the same shape.

| Function | Content |
|---|---|
| `bs_price(S,K,T,r,q,σ,cp)` | Black-Scholes-Merton; returns intrinsic value for T ≤ 0 |
| `bs_greeks(...)` | delta / gamma / vega (per unit vol) / theta (per year) / rho |
| `implied_vol(price, ...)` | Brent root search; returns NaN when out of bounds |
| `barrier_price(S,K,H,T,r,q,σ,cp,direction,knock,rebate)` | Reiner-Rubinstein single barrier with the six terms A–F and rebate; handles already knocked-out and expired cases |
| `bgk_shift(H,σ,dt,direction)` | Broadie-Glasserman-Kou continuity correction |

`cp = +1/−1` instead of strings makes vectorisation easier.

### ⑤ `engines/base.py`: engine base class and registry

```python
class PricingEngine:
    _handlers: dict[type, Handler]      # one registry per subclass (__init_subclass__)

    @classmethod
    def handles(cls, *types):           # decorator: register (engine, product type) → function
    def price(self, inst, mkt):         # walks type(inst).__mro__ for a handler, else NotSupported
```

`PricingResult` is the common return value:

```python
@dataclass
class PricingResult:
    pv: float
    greeks: dict = {}          # analytic greeks if available
    std_err: float | None      # Monte Carlo standard error
    details: dict = {}         # diagnostics such as sigma, T, hit_prob, approximation
```

**Why a registry?** Adding a product = one dataclass + one handler per engine. Adding an engine =
one subclass + a set of handlers. The two do not affect each other, and existing code stays
unchanged.

### ⑥ `engines/analytic_engine.py`: analytic engine

| Product | Decomposition | Greeks |
|---|---|---|
| Warrant | `bs_price × ratio` | closed form |
| Discount | `e^{-qT}S − Call(cap)` | closed form (from the call's greeks) |
| Bonus | `e^{-qT}S + DOP(K=bonus, H=barrier) [− Call(cap)]` | none (bump) |
| KnockOut with expiry | DO call / UO put, rebate = stop-loss buffer | none (bump) |
| KnockOut open-end | intrinsic value | delta = ±ratio |
| KnockOut `"close"` with expiry | **raises `NotSupported`** (see §7) | — |
| Faktor | intraday value = `last_value × (1 + direction×factor×intraday return)`, incl. intraday reset | delta |

### ⑦ `engines/montecarlo.py`: Monte Carlo engine

```python
MonteCarloEngine(n_paths=100_000, steps_per_year=252, seed=42,
                 antithetic=True, barrier_correction=True)
```

- `simulate_gbm()`: log-Euler with antithetic pairs; returns an `(n_paths, n_steps+1)` array.
- The seed is fixed for every call, so bump greeks use **common random numbers** and the finite
  differences are smooth.
- Continuous-barrier products use BGK to move the barrier towards spot by `H·exp(±0.5826σ√dt)`,
  so that discrete monitoring matches the continuous price.
- For Knock-Outs with a rebate, the step of the first touch is recorded and the rebate is
  discounted with `e^{-r t_hit}`.
- `daily_close_knockout()` (close-monitored Mini-Future): the stop-loss is checked only at closes; the probability
  of an intraday touch of the strike between two closes is sampled from a **Brownian bridge**,
  `p = exp(−2 ln(S₀/K) ln(S₁/K) / (σ²dt))`.
- `bridge_touch_probability()` is exported separately so it can be tested on its own.
- Faktor: simulates one year of daily paths and reports mean, median and loss probability
  (to show volatility drag).

### ⑧ `greeks.py`: bump-and-revalue

```python
bump_greeks(inst, mkt, engine, spot_rel=1%, vol_abs=1pt, rate_abs=1bp, theta_days=1)
```

Central differences for delta / gamma / vega / rho, a one-day forward step for theta. Works with
any engine. `warrant_implied_vol(w, mkt, quote)` handles the Bezugsverhältnis and then calls
`implied_vol`.

**Note:** when the surface is parameterised in log-forward moneyness, a spot bump changes the vol
at a fixed strike (sticky-moneyness), so the bump delta ≠ the closed-form sticky-strike delta.
With `FlatVol` the two agree to 1e-6. This reflects real smile dynamics, not a bug.

### ⑨ `batch.py`: book-level pricing

```python
price_book(book, mkt, engine=None, greeks="auto") -> pd.DataFrame
```

With the analytic engine, products of the same type are **stacked into arrays and priced in one
call**:
- all Warrants → one `bs_price` call
- all Discounts → one `bs_price` call
- all Knock-Outs (grouped by call/put) → one `barrier_price` call; open-end at intrinsic value

The remaining products (Bonus, Faktor, close-monitored Minis) go through `engine.price()` one by one.
With `greeks="auto"`, products without engine greeks are bumped automatically; `"bump"` forces
bumping for all; `"none"` returns prices only.

10,000 Optionsscheine price in under one second.

### ⑩ `lifecycle.py`: daily operations

Daily lifecycle routines for these products:

| Function | Purpose |
|---|---|
| `roll_knockout(ko, ref_rate, days, basis=360)` | overnight financing of open-end KOs: call strike × (1 + (r + spread)·d/360), put uses (r − spread); a Turbo's barrier moves with the strike; raises an error if the strike crosses the stop-loss |
| `adjust_stop_loss(ko, buffer)` | periodic (usually monthly) reset of a Mini-Future's stop-loss to strike × (1 ± buffer) |
| `check_knockout(ko, low, high)` | knock-out check from the intraday low/high |
| `financing_cost_per_day(ko, ref_rate)` | absolute daily change of the strike |
| `factor_daily_close(cert, close, ref_rate)` | Faktor reset at the close; returns a new object |
| `factor_path(cert, daily_returns)` | vectorised path simulation (incl. intraday reset threshold) |
| `volatility_drag(returns, factor)` | daily-reset leverage vs. simple N× holding |

---

## 4. Data flow example

```python
mkt = Market(date(2026, 6, 30), spot=20000, rate=0.02, vol=SVISurface({...}))
b   = BonusCertificate("IDX", 18000, 15500, date(2027, 3, 19), ratio=0.01, cap=18000)

price(b, mkt)                         # AnalyticEngine → PricingResult(pv=..., details={...})
price(b, mkt, MonteCarloEngine())     # same product, other engine → pv with std_err
bump_greeks(b, mkt, AnalyticEngine()) # delta / gamma / vega / theta / rho
price_book([b, w, ko, ...], mkt)      # DataFrame, one row per ISIN
```

Internal call chain (analytic engine, Bonus):

```
price()  →  AnalyticEngine.price()  →  look up _handlers[BonusCertificate]
         →  _bonus(engine, inst, mkt)
              ├─ mkt.tau(expiry)                 time to expiry
              ├─ mkt.vol_at(bonus_level, T)      vol from the surface
              ├─ analytic.barrier_price(...)     DOP
              └─ analytic.bs_price(...)          call at the cap
         →  PricingResult
```

---

## 5. Testing strategy

| File | How it verifies |
|---|---|
| `test_analytic.py` | BS against Hull's textbook example; greeks against finite differences; implied-vol round trip; **27 barrier configurations against Haug, table 4-13** (error < 1e-4); in-out parity to 1e-10 |
| `test_products.py` | per product: decomposition identities, no-arbitrage bounds, edge cases (expired, knocked out), **MC vs. closed form within 3 standard errors** |
| `test_vol_greeks_batch.py` | surfaces reproduce their nodes, linear expiry interpolation, extrapolation; SVI fit recovers its parameters; analytic vs. bump greeks; lifecycle numbers; batch pricing equals single pricing; vectorised performance |
| `test_close_monitored_mini.py` | bridge probability against the GBM first-passage formula; **without a stop-loss, the daily-grid bridge simulation reproduces the Reiner-Rubinstein Turbo price**; analytic engine correctly refuses |

Principle: every formula has at least one **independent** check (textbook reference value, an
identity, or a different numerical method), not just "it runs".

During development these tests caught a real bug: the sign of the BGK correction was wrong (the
barrier must move towards spot, not away from it). It only showed up because MC and the closed
form differed by 15 standard errors.

---

## 6. How to extend

**Add a product** (e.g. Express-Zertifikat):

1. Add an `ExpressCertificate` dataclass to `instruments.py` and validate its terms.
2. Add an `@MonteCarloEngine.handles(ExpressCertificate)` handler in `engines/montecarlo.py`.
3. If there is no closed form, do not register an analytic handler (it raises `NotSupported` automatically).
4. Add tests in `tests/`: payoff edge cases + MC convergence.
5. `batch.py` needs no change (it falls back to one-by-one pricing).

**Add an engine** (e.g. a Monte Carlo kernel written in Rust):

```python
class RustMCEngine(PricingEngine):
    name = "rust_mc"

@RustMCEngine.handles(KnockOut)
def _ko(engine, inst, mkt): ...   # call the PyO3 kernel
```

`price()`, `bump_greeks()` and `price_book()` need no change.

**Add a surface** (e.g. SABR): subclass `_SliceSurface` and implement `_slice_w(idx, k)`; expiry
interpolation is reused.

---

## 7. Known limitations and design decisions

| Limitation | Reason / impact |
|---|---|
| Flat, continuous rates and dividend yield | enough for short-dated retail products; single-stock products around ex-dates will be off |
| No quanto | products on US stocks quoted in EUR would need FX correlation |
| Open-end KOs at intrinsic value only | market convention; a quoted premium (e.g. for gap risk) is treated as part of the quote, and `pricing_case_study.py` shows one way to calibrate it externally |
| Analytic engine refuses close-monitored Minis with expiry | a BGK approximation that ignores intraday strike touches overprices by 8 %, so explicit refusal is better |
| No closed-form greeks for barrier products | bumping is accurate enough; `price_book` falls back automatically |
| No Express-Zertifikat | needs multiple observation dates and multi-asset correlation, beyond the current scope |
