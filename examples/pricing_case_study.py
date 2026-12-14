"""Case study: pricing a book of retail structured products on synthetic market data.

Everything in this script is synthetic: the index level, the vol surface, the product terms
and the quotes. Quotes are generated from a known, skewed SVI surface (plus a bid-ask spread),
and the script then works backwards from the quotes as one would with real market data. Because
the "true" inputs are known, every step can be checked against them.

The products are illustrative. They do not refer to any real issuer or security, and nothing
here is investment advice or an estimate of the risk of any real product.

Run:  python examples/pricing_case_study.py
"""

from datetime import date

import numpy as np
from scipy.optimize import brentq

from zertpricer import (
    AnalyticEngine,
    BonusCertificate,
    DiscountCertificate,
    FlatVol,
    KnockOut,
    Market,
    MonteCarloEngine,
    SVIParams,
    SVISurface,
    Warrant,
    bump_greeks,
    price,
    warrant_implied_vol,
)
from zertpricer.analytic import bs_price
from zertpricer.lifecycle import financing_cost_per_day, roll_knockout

TODAY = date(2026, 6, 30)
SPOT = 20_000.0
RATE = 0.020
RATIO = 0.01
UNDERLYING = "IDX"  # a generic equity index
eng = AnalyticEngine()

# "True" surface used to generate the synthetic quotes: raw SVI with a negative equity skew.
SURFACE = SVISurface(
    {
        0.5: SVIParams(a=0.010, b=0.05, rho=-0.6, m=0.02, sigma=0.12),
        1.0: SVIParams(a=0.020, b=0.10, rho=-0.6, m=0.02, sigma=0.12),
    }
)
MKT = Market(TODAY, SPOT, RATE, 0.0, SURFACE)


def hr(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def synthetic_quote(inst, half_spread):
    """Bid/ask around the model price on the true surface."""
    mid = price(inst, MKT).pv
    return round(mid - half_spread, 2), round(mid + half_spread, 2)


def implied_vol_of(inst, quote, lo=0.05, hi=0.60):
    """Flat vol that reproduces ``quote`` for any instrument (Brent on the engine)."""

    def f(sig):
        return price(inst, Market(TODAY, SPOT, RATE, 0.0, FlatVol(sig))).pv - quote

    return brentq(f, lo, hi)


# --------------------------------------------------------------------------
# 1. Call warrant
# --------------------------------------------------------------------------
hr("1. Call warrant, K 19,500, expiry 15.01.2027")
w = Warrant(UNDERLYING, "call", 19_500.0, date(2027, 1, 15), ratio=RATIO, isin="SYN-WARRANT-1")
bid, ask = synthetic_quote(w, 0.02)
mid = 0.5 * (bid + ask)
T_w = MKT.tau(w.expiry)
true_vol = float(MKT.vol_at(w.strike, T_w))
iv_mid = warrant_implied_vol(w, Market(TODAY, SPOT, RATE), mid)
print(f"synthetic quote         bid {bid:.2f} / ask {ask:.2f}")
print(f"IV backed out of mid    {iv_mid:.2%}   (surface vol at the strike: {true_vol:.2%})")
mkt_w = Market(TODAY, SPOT, RATE, 0.0, FlatVol(iv_mid))
g = price(w, mkt_w).greeks
print("greeks per warrant (vega per vol point, theta per day):")
print(f"  delta {g['delta'] / RATIO:.3f} per index point   vega {g['vega'] * 0.01:.3f}")
print(f"  theta {g['theta'] / 365:.3f}   rho {g['rho'] * 0.01:.3f}")
intrinsic = (SPOT - w.strike) * RATIO
print(
    f"break-even {w.strike + ask / RATIO:,.0f}   intrinsic {intrinsic:.2f}"
    f"   Aufgeld {ask - intrinsic:.2f}   Hebel {SPOT * RATIO / ask:.2f}"
)

# --------------------------------------------------------------------------
# 2. Discount certificate
# --------------------------------------------------------------------------
hr("2. Discount certificate, cap 20,800, expiry 18.06.2027")
d = DiscountCertificate(UNDERLYING, 20_800.0, date(2027, 6, 18), ratio=RATIO, isin="SYN-DISC-1")
bid, ask = synthetic_quote(d, 0.01)
mid = 0.5 * (bid + ask)
T_d = MKT.tau(d.expiry)
iv_d = implied_vol_of(d, mid)
print(f"synthetic quote         bid {bid:.2f} / ask {ask:.2f}")
print(
    f"IV implied by the quote {iv_d:.2%}  (surface vol at the cap,"
    f" {d.cap / SPOT - 1:+.1%} moneyness: {float(MKT.vol_at(d.cap, T_d)):.2%})"
)
flat = min(SPOT, d.cap) * RATIO  # payoff if the index does not move
print(
    f"key figures:  Discount {1 - mid / (SPOT * RATIO):.2%},"
    f" Maximalrendite {d.cap * RATIO / mid - 1:.2%},"
    f" Seitwärtsrendite p.a. {(flat / mid) ** (1 / T_d) - 1:.2%}"
)
mkt_d = Market(TODAY, SPOT, RATE, 0.0, FlatVol(iv_d))
print(
    f"decomposition: index x ratio ({SPOT * RATIO:.2f})"
    f" - call at the cap ({price(d, mkt_d).details['call_at_cap'] * RATIO:.2f})"
)

# --------------------------------------------------------------------------
# 3. Capped bonus certificate
# --------------------------------------------------------------------------
hr("3. Capped bonus certificate, bonus = cap 18,000, barrier 15,500, expiry 19.03.2027")
b = BonusCertificate(
    UNDERLYING,
    18_000.0,
    15_500.0,
    date(2027, 3, 19),
    ratio=RATIO,
    cap=18_000.0,
    isin="SYN-BONUS-1",
)
bid, ask = synthetic_quote(b, 0.15)
mid = 0.5 * (bid + ask)
T_b = MKT.tau(b.expiry)
pv_bonus = b.bonus_level * RATIO * np.exp(-RATE * T_b)
print(f"synthetic quote         bid {bid:.2f} / ask {ask:.2f}")
print(
    f"PV of the {b.bonus_level * RATIO:.0f} bonus     {pv_bonus:.2f}  -> the knock-in put is worth"
    f" {pv_bonus - mid:.2f}"
)
iv_b = implied_vol_of(b, mid)
print(
    f"IV implied by the quote {iv_b:.2%}  (barrier at {b.barrier / SPOT - 1:+.1%};"
    f" one flat vol summarises a skewed surface)"
)
mkt_b = Market(TODAY, SPOT, RATE, 0.0, FlatVol(iv_b))
rm = price(b, mkt_b, MonteCarloEngine(n_paths=200_000, seed=1))
print(
    f"MC cross-check          {rm.pv:.2f} ± {rm.std_err:.2f},"
    f" P(barrier hit) {rm.details['hit_prob']:.1%}"
)
gb = bump_greeks(b, mkt_b, eng)
print(
    f"greeks: delta {gb['delta'] / RATIO:.3f} per index point, vega {gb['vega'] * 0.01:.3f}"
    f" per vol point (negative: the holder is short a down-and-in put)"
)

# --------------------------------------------------------------------------
# 4. Open-end turbo
# --------------------------------------------------------------------------
hr("4. Open-end turbo long, strike = knock-out 18,350")
ko = KnockOut(UNDERLYING, "call", 18_350.0, 18_350.0, None, ratio=RATIO, isin="SYN-TURBO-1")
r = price(ko, Market(TODAY, SPOT, RATE))
ask = round(r.pv + 0.01, 2)
print(
    f"intrinsic {r.pv:.3f}   synthetic ask {ask:.2f}   Hebel {SPOT * RATIO / ask:.2f}"
    f"   distance to barrier {1 - ko.strike / SPOT:.2%}"
)
for spread in (0.015, 0.020, 0.025):
    ko_s = KnockOut(
        UNDERLYING, "call", 18_350.0, 18_350.0, None, ratio=RATIO, financing_spread=spread
    )
    cost = financing_cost_per_day(ko_s, RATE) * RATIO
    print(
        f"  overnight roll @ {RATE:.1%} + {spread:.1%}: strike -> "
        f"{roll_knockout(ko_s, RATE).strike:,.2f}"
        f"  ({cost:.4f} EUR/day, {cost / ask * 365:.1%} p.a. of the price)"
    )

# --------------------------------------------------------------------------
# 5. Near-barrier open-end turbos: calibrating a gap-risk premium
# --------------------------------------------------------------------------
hr("5. Ten synthetic open-end turbos within 1 % of the barrier")
# Synthetic quotes: intrinsic + an overnight put struck at the barrier (gap vol 18 %) + noise.
# The point is to test whether the calibration recovers a known parameter.
TRUE_GAP_VOL = 0.18
T_GAP = 1 / 365
rng = np.random.default_rng(7)
dists = np.array([60, 75, 90, 105, 120, 135, 150, 165, 180, 195], float)
ratios = np.array([0.01, 0.01, 0.001, 0.01, 0.001, 0.01, 0.01, 0.001, 0.01, 0.01])
prem_true = bs_price(SPOT, SPOT - dists, T_GAP, RATE, 0.0, TRUE_GAP_VOL, -1)
prem_noisy = prem_true * (1 + 0.08 * rng.standard_normal(dists.size))
asks = np.round((dists + prem_noisy) * ratios + 0.01, 2)

print(f"{'id':6s} {'KO':>10s} {'dist%':>6s} {'intrinsic':>9s} {'ask':>6s} {'premium/unit':>13s}")
premium = []
for i, (dd, ratio, a) in enumerate(zip(dists, ratios, asks, strict=True)):
    inst = KnockOut(UNDERLYING, "call", SPOT - dd, SPOT - dd, None, ratio=ratio)
    intr = price(inst, Market(TODAY, SPOT, RATE)).pv
    premium.append((a - intr) / ratio)
    print(
        f"SYN-{i:02d} {SPOT - dd:10,.2f} {dd / SPOT:6.2%} {intr:9.3f} {a:6.2f}"
        f" {(a - intr) / ratio:13.1f}"
    )
premium = np.array(premium)


def gap_put(sig):
    return bs_price(SPOT, SPOT - dists, T_GAP, RATE, 0.0, sig, -1)


sig_gap = brentq(lambda s: np.sum(gap_put(s) - premium), 0.05, 3.0)
fit = gap_put(sig_gap)
print(
    "\nOne possible model-based explanation of a premium over intrinsic value is"
    " compensation for overnight gap risk through the barrier."
)
print(
    f"calibrated overnight gap vol: {sig_gap:.1%} (true value used to generate the quotes:"
    f" {TRUE_GAP_VOL:.0%}); RMSE {np.sqrt(np.mean((fit - premium) ** 2)):.1f} index points"
)

# --------------------------------------------------------------------------
# 6. Mini futures: stop-loss buffer and residual value
# --------------------------------------------------------------------------
hr("6. Mini futures long / short with a 1 % stop-loss buffer")
mkt = Market(TODAY, SPOT, RATE)
minis = [
    ("SYN-MINI-L", "call", 18_900.0, 19_089.0),
    ("SYN-MINI-S", "put", 21_150.0, 20_938.5),
]
for name, cp, k, sl in minis:
    m = KnockOut(UNDERLYING, cp, k, sl, None, ratio=RATIO, financing_spread=0.015, isin=name)
    r = price(m, mkt)
    print(
        f"{name} {cp:4s} strike {k:,.2f} stop-loss {sl:,.2f} (buffer {abs(sl / k - 1):.2%})"
        f"  intrinsic {r.pv:.2f}  Hebel {SPOT * RATIO / r.pv:.2f}"
    )
    print(
        f"        residual value if the stop-loss is hit (best case):"
        f" {m.knockout_rebate * RATIO:.2f} EUR  vs. classic turbo: ~0"
    )
    print(
        f"        after tomorrow's roll @ {RATE:.1%} -/+ 1.5 %: strike"
        f" {roll_knockout(m, RATE).strike:,.2f}, stop-loss unchanged"
    )

# --------------------------------------------------------------------------
# 7. Close-monitored vs. classic mini future
# --------------------------------------------------------------------------
hr("7. Close-monitored vs. classic mini future, same terms, 6 months (MC)")
exp6 = date(2026, 12, 30)
K, SL = 18_900.0, 19_089.0
mkt_s = Market(TODAY, SPOT, RATE, 0.0, FlatVol(0.20))
mc = MonteCarloEngine(n_paths=200_000, seed=11)
classic = KnockOut(UNDERLYING, "call", K, SL, exp6, ratio=RATIO)
closem = KnockOut(UNDERLYING, "call", K, SL, exp6, ratio=RATIO, barrier_monitoring="close")
rc, rs = price(classic, mkt_s, mc), price(closem, mkt_s, mc)
print("Assumptions: GBM, flat vol 20 %, rate 2 %, 200,000 paths, daily closes.")
print(
    f"classic (intraday stop-loss)       analytic {price(classic, mkt_s).pv:.3f}"
    f"  MC {rc.pv:.3f} ± {rc.std_err:.3f}  P(stop) {rc.details['hit_prob']:.1%}"
)
print(
    f"close-monitored (stop at close)    MC {rs.pv:.3f} ± {rs.std_err:.3f}"
    f"  P(ended) {rs.details['hit_prob']:.1%},"
    f" ended by an intraday strike touch (no residual) {rs.details['strike_touch_prob']:.1%}"
)
print(
    "Model-implied probabilities under the stated assumptions only: close monitoring means"
    " fewer stop-outs, but a move through the strike between two closes ends the product"
    " with no residual value. The Brownian-bridge term measures exactly that."
)
