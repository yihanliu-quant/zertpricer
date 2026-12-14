# zertpricer

[![CI](https://github.com/yihanliu-quant/zertpricer/actions/workflows/ci.yml/badge.svg)](https://github.com/yihanliu-quant/zertpricer/actions/workflows/ci.yml)

Pricing library for German retail structured products — *Optionsscheine, Discount-, Bonus-,
Knock-Out- und Faktor-Zertifikate* — built as a small, production-style Python package:
immutable instrument objects, pluggable pricing engines, vectorised batch valuation, daily
lifecycle routines, and a test suite that pins every formula to published reference values.

Bewertungsbibliothek für deutsche Retail-Derivate. Instrumente sind reine Datenobjekte (die
Endgültigen Bedingungen), Bewertungsmodelle sind austauschbare Engines — dieselbe Trennung wie
Instrument/Valuation in Handelssystemen (z. B. Front Arena).

> **Disclaimer.** This is an independent, personal project for educational and illustrative
> purposes. It is not affiliated with, endorsed by, or representative of any financial
> institution or product issuer. All models, assumptions and interpretations are my own and do
> not reflect the views, systems or pricing methods of any current or former employer. The
> examples use synthetic data and do not refer to real securities. Nothing here is investment
> advice, an investment recommendation or an executable quote; model outputs depend on the
> stated assumptions and are not estimates of the risk of any real product.

## Products

| Instrument | Decomposition | Analytic | Monte Carlo |
|---|---|---|---|
| `Warrant` (Optionsschein) | vanilla × Bezugsverhältnis | Black-Scholes-Merton + closed-form greeks | ✓ |
| `DiscountCertificate` | e^{-qT}·S − Call(cap) ≡ cap·e^{-rT} − Put(cap) | ✓ + greeks | ✓ |
| `BonusCertificate` (+ cap) | zero-strike call + down-and-out put(K=bonus, H=barrier) [− Call(cap)] | Reiner-Rubinstein | ✓ (BGK-corrected barrier) |
| `KnockOut` — Turbo / Open-End Turbo / Mini-Future | down-and-out call / up-and-out put, barrier at (Turbo) or beyond (Mini-Future) strike, rebate = Stop-Loss buffer | ✓ (open-end: intrinsic) | ✓ with rebate at hit time |
| `KnockOut(barrier_monitoring="close")` — close-monitored Mini-Future | Stop-Loss observed at daily closes only; intraday strike touch = total loss | open-end: intrinsic; with expiry: no closed form | ✓ daily grid + Brownian-bridge strike touch |
| `FactorCertificate` | daily-reset constant leverage | intraday value incl. intraday reset | ✓ 1y distribution (volatility drag) |

Vol surfaces: `FlatVol`, `TotalVarianceSurface` (cubic spline in log-moneyness on total variance,
linear-in-w between expiries, flat extrapolation), `SVISurface` + `fit_svi` (Gatheral raw SVI).

## Install & test

```bash
pip install -e ".[dev]"
pytest
ruff check src tests examples
python examples/demo.py               # synthetic book, SVI surface, greeks, lifecycle
python examples/pricing_case_study.py # synthetic quotes from a known surface, worked backwards
```

## Usage

```python
from datetime import date
from zertpricer import *
from zertpricer.lifecycle import roll_knockout

mkt = Market(date(2026, 9, 18), spot=18000, rate=0.03, vol=FlatVol(0.18))
exp = date(2027, 3, 19)

# Instrument = contract terms only
turbo = KnockOut("DAX", "call", strike=16000, barrier=16000, expiry=exp, ratio=0.01)
bonus = BonusCertificate("DAX", bonus_level=19500, barrier=15000, expiry=exp, ratio=0.01)

# Engine = valuation method; swap without touching the instrument
price(turbo, mkt).pv                                       # closed form
price(turbo, mkt, MonteCarloEngine(n_paths=200_000)).pv    # cross-check, with std_err
bump_greeks(bonus, mkt, AnalyticEngine())                  # engine-agnostic greeks

# Book-level, vectorised
price_book([turbo, bonus, Warrant("DAX", "put", 17000, exp, 0.01)], mkt)   # -> pandas DataFrame

# Daily ops: roll the financing level of an open-end product over a weekend
oe = KnockOut("DAX", "call", 16000, 16000, expiry=None, financing_spread=0.02)
roll_knockout(oe, ref_rate=0.035, days=3)   # strike 16000 -> 16007.33
```

## Documentation

* [Product guide](docs/products.md): structure, option decomposition and key figures for every product, with synthetic examples
* [Architecture](docs/architecture.md): module-by-module walkthrough, data flow, testing strategy and how to extend the library

## Design

```
instruments.py   frozen dataclasses: terms only, validated in __post_init__
market.py        Market snapshot (spot, r, q, vol surface) + bump() for scenario/greeks
vol/             VolSurface interface; spline & SVI implementations
analytic.py      vectorised BSM, implied vol (Brent), Reiner-Rubinstein barriers w/ rebate
engines/base.py  PricingEngine + per-(engine, instrument-type) handler registry
engines/…        AnalyticEngine, MonteCarloEngine (antithetic, common random numbers, BGK shift)
greeks.py        bump-and-revalue for any engine
batch.py         price_book(): groups homogeneous instruments into single NumPy calls
lifecycle.py     roll_knockout, adjust_stop_loss, check_knockout, factor_daily_close, factor_path
```

Adding a product = one dataclass + one handler per engine. Adding a model = one `PricingEngine`
subclass; existing instruments, greeks and batch code keep working.

## Verification

* Black-Scholes against Hull's textbook example; greeks against finite differences.
* All 27 barrier configurations against Haug, *Option Pricing Formulas*, table 4-13 (abs 1e-4).
* In-out parity for every barrier type; MC agrees with closed forms within 3 standard errors
  (this is what caught the sign of the BGK continuity correction during development).
* Discount certificate: both put-call-parity decompositions agree to 1e-10.
* Turbo: price ≈ intrinsic, vega a small fraction of the equivalent warrant's.
* Faktor: −10 % / +11.1 % round trip loses 13.3 % at 4× — the textbook volatility-drag case.
* Brownian-bridge daily-grid MC with no Stop-Loss reproduces the continuous Reiner-Rubinstein
  Turbo price within MC error - the validation of the close-monitored Mini-Future machinery.
* 10 000-warrant book prices in well under a second (vectorised path).

## Case study (examples/pricing_case_study.py)

All inputs are synthetic: a generic index at 20,000, a rate of 2 % and a skewed SVI surface.
Quotes are generated from that surface plus a bid-ask spread, and the script then works
backwards from the quotes as one would with market data. Because the true inputs are known,
every step can be checked.

| Product (synthetic) | What the library shows |
|---|---|
| Call warrant K 19,500 | implied vol backed out of the mid quote matches the surface vol at the strike (19.13 % vs 19.14 %); greeks, break-even, Aufgeld, Hebel |
| Discount certificate, cap 20,800 | implied vol at the cap recovered exactly (17.89 %, call-side skew); Discount 6.12 %, Maximalrendite 10.78 %, Seitwärtsrendite 6.75 % p.a. |
| Capped bonus 18,000 / barrier 15,500 | knock-in put worth 4.15 of a 177.43 bonus PV; one flat vol of 21.63 % summarises the skew; MC agrees (173.32 ± 0.02); negative vega |
| Open-end turbo, KO 18,350 | price = intrinsic value; overnight roll of the financing level at rate + spread |
| 10 turbos < 1 % from the barrier | quotes built with an 18 % overnight gap vol plus noise; calibrating a gap-risk premium (overnight put at the barrier) recovers 19.2 % |
| Mini futures long / short, 1 % buffer | stop-loss buffer, residual value, daily roll |
| Close-monitored vs. classic mini, 6 months | under the stated assumptions (GBM, 20 % vol, 200,000 paths): fewer stop-outs (70.7 % vs 74.2 %), but 36.7 % of paths end through an intraday strike touch with no residual value |

## Known limitations

* Flat continuous rate and dividend yield only - no curve, no discrete dividends (matters for
  single-stock certificates around ex-dates), no quanto (USD underlyings quoted in EUR).
* Open-end products are valued at intrinsic value; any premium over intrinsic value (e.g. for
  gap risk) is not part of the model (the case study shows one way to calibrate it externally).
* Express-Zertifikate (autocallables) are not implemented.
* Vega/theta for barrier products are bump-and-revalue only (no closed-form barrier greeks).

## Notes on conventions

* Open-end Knock-Outs are valued at intrinsic value; a quoted *Aufgeld* (e.g. for gap risk) is
  treated as part of the quote, not of fair value.
* The bump greeks respect the surface's dynamics: with an SVI/spline surface in log-forward
  moneyness a spot bump moves the vol at fixed strike (sticky-moneyness), so bump delta ≠
  closed-form sticky-strike delta. With `FlatVol` they agree to 1e-6 (see `examples/demo.py`).
* Rates and dividends are flat and continuous; day count ACT/365 for option time, ACT/360 for
  financing-level rolls (market convention for Knock-Outs).

## License

MIT, see [LICENSE](LICENSE).
