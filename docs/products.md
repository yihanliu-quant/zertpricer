# German Retail Structured Products

This document describes the products covered by zertpricer. For each product it explains the
**structure, the option decomposition, how it is priced, who buys it, and how it is represented
in code**. The examples use the synthetic market of `examples/pricing_case_study.py`
(a generic index at 20,000, rate 2 %, skewed SVI surface). They do not refer to real securities.

The German market (BSW classification, formerly DDV) splits structured products into two groups:

| Group | Share of outstanding volume | Share of turnover | Covered here |
|---|---|---|---|
| **Anlageprodukte** (investment products) | ~90 %+ | small | Discount, Bonus (incl. Capped) |
| **Hebelprodukte** (leverage products) | a few percent | the bulk | Optionsschein, Turbo, Open-End Turbo, Mini-Future (incl. close-monitored), Faktor |

Common features of all products:
- They are **issuer debt** (Inhaberschuldverschreibung) and carry issuer credit risk (Emittentenrisiko).
- **Bezugsverhältnis** (ratio, `ratio` in code): how many units of the underlying one security
  refers to. DAX products usually have 0.01 (1 security = 0.01 DAX; DAX at 25,000 → EUR 250).
- The issuer is the only market maker and quotes on several venues at once, e.g. Frankfurt,
  Stuttgart (EUWAX) and gettex.

---

## 1. Optionsschein (warrant)

### Structure
A securitised plain European option. A call pays `max(S_T − K, 0) × ratio` at expiry, a put pays
`max(K − S_T, 0) × ratio`.

### Differences to listed options (Eurex)
- Long only; investors cannot sell short
- Small notional, suitable for retail
- The bid–ask spread covers the issuer's hedging, execution and inventory costs as well as its margin
- Issuer credit risk

### Pricing
Black-Scholes-Merton. The key input is implied volatility, which can be backed out of the quote.

### Key figures (as commonly shown on German product pages)
| Figure | Meaning |
|---|---|
| Innerer Wert | intrinsic value `max(S−K,0)×ratio` |
| Aufgeld | price − intrinsic value = time value |
| Hebel | `S×ratio / price`, simple leverage |
| Omega | Hebel × delta, effective elasticity |
| Break-Even | `K + price/ratio` (call) |

### Who buys it
Investors who want a leveraged directional bet and can carry theta decay and vega risk.

### Code
```python
Warrant("IDX", "call", strike=19_500, expiry=date(2027, 1, 15), ratio=0.01)
```

### Example (synthetic)
Call K 19,500, expiry 15.01.2027, ratio 0.01. Synthetic quote 14.96 / 15.00. The implied vol
backed out of the mid quote is 19.13 % (surface vol at the strike: 19.14 %). Delta 0.628 per
index point, vega 0.558 per vol point, theta −0.033 per day, Hebel 13.33.

---

## 2. Discount-Zertifikat (discount certificate)

### Structure
Buy the underlying below spot, with the upside capped. Pays `min(S_T, Cap) × ratio` at expiry.

### Decomposition
```
Discount = long underlying − short Call(K = Cap)
         = e^{-qT}·S − Call(Cap)
         = Cap·e^{-rT} − Put(Cap)        (put-call parity)
```
The discount is the premium of the short call.

### Relation to the Aktienanleihe (reverse convertible)
Economically almost identical (one is bought at a discount, the other pays a high coupon);
the differences are tax treatment and legal form.

### Key figures
| Figure | Formula |
|---|---|
| Discount | `1 − price / (S×ratio)` |
| Maximalrendite | `Cap×ratio / price − 1` |
| Seitwärtsrendite p.a. | annualised return if the underlying does not move: `(min(S,Cap)×ratio / price)^{1/T} − 1` |
| Abstand zum Cap | `Cap/S − 1` |

### Who buys it
Investors who are mildly bullish or expect a sideways market and give up large gains for a buffer.

### Code
```python
DiscountCertificate("IDX", cap=20_800, expiry=date(2027, 6, 18), ratio=0.01)
```

### Example (synthetic)
Cap 20,800, expiry 18.06.2027. Synthetic quote 187.75 / 187.77. Discount 6.12 %,
Maximalrendite 10.78 %, Seitwärtsrendite 6.75 % p.a. The implied vol backed out of the quote is
17.89 %, lower than the warrant's 19.13 %, because the cap sits +4 % on the call side, where vol is
lower (skew).

---

## 3. Bonus-Zertifikat (bonus certificate)

### Structure
- If the underlying **never touches** the barrier during the life of the product, the investor
  gets at least the bonus level at expiry (more if the underlying is higher).
- If it does touch the barrier, the product becomes a plain tracker and settles at S_T.
- **Capped Bonus**: an additional cap; the premium of the short call buys a higher bonus level
  or a lower barrier.

### Decomposition
```
Bonus        = zero-strike call (= long underlying) + down-and-out put(K = bonus, H = barrier)
Capped Bonus = the above − Call(Cap)
```

### Pricing
The down-and-out put has a closed form (Reiner-Rubinstein 1991) under continuous monitoring.
The library cross-checks it with Monte Carlo (discrete monitoring + BGK correction).

### Risk profile
- Far above the barrier, delta is small (bond-like) but vega is negative: the investor has
  effectively **sold a down-and-in put**.
- Near the barrier, gamma becomes very large.

### Key figures
| Figure | Formula |
|---|---|
| Abstand zur Barriere | `1 − barrier/S` |
| Bonusrendite p.a. | `(bonus×ratio / price)^{1/T} − 1` |

### Who buys it
Mildly bullish investors who want downside protection without the cap of a discount
certificate (uncapped version).

### Code
```python
BonusCertificate("IDX", bonus_level=18_000, barrier=15_500,
                 expiry=date(2027, 3, 19), ratio=0.01, cap=18_000)
```

### Example (synthetic, Capped Bonus)
Bonus = Cap = 18,000, barrier 15,500 (−22.5 %), expiry 19.03.2027. Synthetic quote
173.13 / 173.43. The present value of EUR 180 is 177.43, so the implied knock-in put is worth
EUR 4.15. One flat vol of 21.63 % reproduces the quote. Monte Carlo gives 173.32 ± 0.02, and vega
is negative (−0.564 per vol point).

---

## 4. Knock-Out products

The largest product group by turnover in Germany. Common feature: **the barrier is at (or very
close to) the strike**, so time value is very small, the price ≈ intrinsic value and volatility
matters little. This transparency and easy-to-compute leverage is why retail investors like them.

### 4.1 Turbo (with expiry)

- Call pays `(S_T − K) × ratio`; if S touches K (= knock-out barrier) during the life, it expires.
- Decomposition: **down-and-out call with barrier = strike**.
- Price = intrinsic value + Aufgeld; the Aufgeld is financing cost (interest until expiry) plus
  a risk charge (gap risk).
- After a knock-out, issuers typically pay a token amount such as EUR 0.001 (economically zero).

```python
KnockOut("IDX", "call", strike=16_000, barrier=16_000, expiry=date(2027, 3, 19), ratio=0.01)
```

### 4.2 Open-End Turbo (no expiry)

- Same as above, but without an expiry date.
- The financing cost is not in the price; instead the **Basispreis (strike) is raised every day**:
  ```
  K_new = K × (1 + (EURSTR + spread) × days/360)      long
  K_new = K × (1 + (EURSTR − spread) × days/360)      short (K falls when spread > EURSTR)
  ```
- The barrier moves with the strike.
- Day traders who buy and sell within the day pay no financing cost.
- Price = intrinsic value (+ a gap-risk Aufgeld close to the barrier).

```python
oe = KnockOut("IDX", "call", 18_350, 18_350, expiry=None, ratio=0.01, financing_spread=0.02)
roll_knockout(oe, ref_rate=0.02, days=3)    # weekend, three days: strike → 18,356.12
```

**Example (synthetic).** Strike = KO = 18,350, index at 20,000 → intrinsic value
(20,000 − 18,350) × 0.01 = **16.50**. Leverage 12.11.

**Premium of products close to the barrier.** Quotes of open-end turbos very close to the
barrier can be above intrinsic value. One possible model-based explanation is compensation for
overnight gap risk: a gap through the barrier cannot be hedged. The library can model this as an
overnight put with its strike at the barrier. In the case study, synthetic quotes are built with
an 18 % overnight gap vol plus noise, and the calibration recovers 19.2 %.

### 4.3 Mini-Future

- Open-end, with a Finanzierungslevel (= strike) and a stop-loss **above** it (call).
- When the stop-loss is touched, the issuer unwinds the hedge and pays back
  `Auflösungskurs − strike` as residual value (unlike a Turbo, which goes to zero).
- Purpose: the investor does not lose everything; the issuer avoids gap risk.
- The strike is adjusted daily (as for Open-End Turbos); the stop-loss is usually reset monthly.

```python
mini = KnockOut("IDX", "call", 18_900, 19_089, expiry=None, ratio=0.01)
mini.knockout_rebate                  # 189 points → EUR 1.89 best-case residual value
adjust_stop_loss(mini, buffer=0.01)   # monthly reset of the stop-loss to strike × 1.01
```

**Example (synthetic).** Long strike 18,900 / stop-loss 19,089 and short strike 21,150 /
stop-loss 20,938.50, both with a 1 % buffer. Intrinsic values 11.00 / 11.50; best-case residual
values EUR 1.89 / 2.12.

### 4.4 Close-monitored Mini-Future

- The stop-loss is **observed only at the daily close** (not intraday) → fewer knock-outs.
- But an intraday touch of the **strike itself** still terminates the product, with no residual
  value (Auflösungskurs = strike).
- So close monitoring trades fewer stop-outs for a higher risk of a total loss.

Pricing: no closed form. The library uses Monte Carlo: the stop-loss is checked on daily closes,
and the probability of an intraday touch of the strike between two closes comes from a
Brownian bridge. The BGK approximation (which ignores intraday touches) overprices by about 8 %,
so the analytic engine explicitly refuses this product.

```python
closem = KnockOut("IDX", "call", 18_900, 19_089, expiry=date(2026, 12, 30),
                  ratio=0.01, barrier_monitoring="close")
price(closem, mkt, MonteCarloEngine())   # details include hit_prob and strike_touch_prob
```

Synthetic example, six months, under stated assumptions (GBM, flat vol 20 %, rate 2 %,
200,000 paths): the classic Mini-Future is stopped out in 74.2 % of paths (always with a residual
value); the close-monitored version ends in 70.7 % of paths, and **36.7 % of all paths end through
an intraday strike touch with no residual value**. These are model-implied numbers, not estimates
for any real product.

### 4.5 Knock-Out overview

| | Turbo | Open-End Turbo | Mini-Future | Close-monitored Mini |
|---|---|---|---|---|
| Expiry | yes | no | no | no |
| Barrier vs strike | equal | equal | above (call) | above (call) |
| Financing cost | in the price (Aufgeld) | daily strike adjustment | daily strike adjustment | daily strike adjustment |
| Knock-out monitoring | intraday | intraday | intraday | close (stop-loss) + intraday (strike) |
| After knock-out | EUR 0.001 | EUR 0.001 | residual value | residual value or total loss |
| Pricing in the library | DO call closed form + MC | intrinsic value | intrinsic value (with expiry: DO call with rebate) | MC only |

---

## 5. Faktor-Zertifikat (factor certificate)

### Structure
Tracks the **daily** return of the underlying with constant leverage (e.g. 4×) and resets at
every close:
```
V_t = V_{t−1} × (1 + direction × factor × r_t − financing_t)
```
Intraday value = `last_value × (1 + direction × factor × (S / last_close − 1))`.

It is not an option but a leveraged position that is rebalanced daily.

### Main pitfall: path dependence / volatility drag
The underlying falls 10 % and then rises 11.1 % (back to the start). A 4× factor certificate:
`0.6 × 1.444 = 0.867`, a **loss of 13.3 %**. In a choppy market, holding it for long loses money.

A one-year risk-neutral Monte Carlo: the mean is ≈ the starting value (after discounting), but
**the median is clearly lower and about 2/3 of paths lose money**. The distribution is right-skewed:
most holders lose, a few win a lot.

### Difference to Knock-Outs
| | Knock-Out | Faktor |
|---|---|---|
| Leverage | changes with the underlying (rises sharply near the barrier) | constant |
| Knock-out | yes | no, only an intraday reset if the move exceeds a threshold |
| Holding period | short to medium term | intraday / very short term |

### Who buys it
Intraday and short-term traders, often beginners, and a focus of regulatory warnings.

### Code
```python
f = FactorCertificate("DAX", factor=4, direction="long", last_value=10.0, last_close=18_000)
price(f, mkt.bump(spot_mult=1.02)).pv     # 10.8 (intraday +2 % → +8 %)
factor_daily_close(f, close=18_360)       # reset at the close, returns a new object
volatility_drag([-0.10, 1/0.9 - 1], 4)    # (-0.133, 0.0)
```

---

## 6. Quick reference

| Product | Core option | Closed form? | Main risk | Class |
|---|---|---|---|---|
| Optionsschein | vanilla | BSM | vol, theta | `Warrant` |
| Discount | short call | BSM | downside | `DiscountCertificate` |
| Bonus / Capped Bonus | long DO put [+ short call] | Reiner-Rubinstein | gamma near barrier, negative vega | `BonusCertificate` |
| Turbo | DO call, H = K | Reiner-Rubinstein | gap knock-out | `KnockOut` |
| Open-End Turbo | as above, no expiry | intrinsic value | gap knock-out, financing cost | `KnockOut(expiry=None)` |
| Mini-Future | DO call, H > K, with rebate | intrinsic value / RR | financing cost | `KnockOut(barrier > strike)` |
| Close-monitored Mini | two barriers (close + intraday) | no, MC | intraday total loss | `KnockOut(barrier_monitoring="close")` |
| Faktor | daily rebalancing | recursion | path dependence | `FactorCertificate` |

## 7. One underlying, three implied vols

Flat implied vols backed out of the three synthetic products in the case study:

| Product | Sensitive strike | Position | Implied vol |
|---|---|---|---|
| Discount | Cap 20,800 | +4.0 % (call side) | 17.89 % |
| Optionsschein | K 19,500 | −2.5 % | 19.13 % |
| Capped Bonus | Bonus/Cap 18,000, barrier 15,500 | −10 % / −22.5 % (put side) | 21.63 % |

This is the **negative skew** of equity index options: the lower the strike, the higher the vol.
If quotes of different products on the same underlying are consistent with one vol surface,
backing out their implied vols reveals the shape of that surface. This is why
`TotalVarianceSurface` and `SVISurface` exist. (Whether a real issuer prices this way is a
modelling assumption, not something quotes alone can confirm.)

## 8. References

- BSW (Bundesverband für strukturierte Wertpapiere, formerly DDV): product classification and monthly statistics, derbsw.de
- Haug, *The Complete Guide to Option Pricing Formulas*, 2nd ed., ch. 4 (barrier formulas and reference values)
- Broadie, Glasserman, Kou (1997), *A Continuity Correction for Discrete Barrier Options*
- Gatheral (2004), *A parsimonious arbitrage-free implied volatility parameterization* (SVI)
