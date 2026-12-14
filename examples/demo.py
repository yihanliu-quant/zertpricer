"""End-to-end walk-through: build a market, price a small issuer book, run the daily roll.

Run:  python examples/demo.py
"""

from datetime import date, timedelta

import numpy as np
import pandas as pd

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
    Warrant,
    bump_greeks,
    price,
    price_book,
)
from zertpricer.lifecycle import adjust_stop_loss, roll_knockout, volatility_drag

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)
pd.set_option("display.float_format", "{:,.4f}".format)

today = date(2026, 9, 18)
exp_6m = date(2027, 3, 19)
exp_1y = date(2027, 9, 17)

# --- 1. Market: DAX with an SVI smile (negative skew, term structure) ---------------------
surface = SVISurface(
    {
        0.25: SVIParams(a=0.004, b=0.08, rho=-0.6, m=0.0, sigma=0.10),
        0.50: SVIParams(a=0.008, b=0.10, rho=-0.55, m=0.0, sigma=0.15),
        1.00: SVIParams(a=0.018, b=0.12, rho=-0.5, m=0.0, sigma=0.20),
    }
)
mkt = Market(today, spot=18000.0, rate=0.03, div_yield=0.0, vol=surface)
T6 = mkt.tau(exp_6m)
print("6M implied vol at 90% / 100% / 110% moneyness:")
for m in (0.9, 1.0, 1.1):
    print(f"  {m:.0%}: {float(mkt.vol_at(18000 * m, T6)):.2%}")

# --- 2. A small issuer book on DAX --------------------------------------------------------
book = [
    Warrant("DAX", "call", 18000, exp_6m, ratio=0.01, isin="DE000CALL18K"),
    Warrant("DAX", "put", 17000, exp_6m, ratio=0.01, isin="DE000PUT17K"),
    DiscountCertificate("DAX", cap=18500, expiry=exp_6m, ratio=0.01, isin="DE000DISC185"),
    BonusCertificate("DAX", 19500, 15000, exp_1y, ratio=0.01, isin="DE000BONUS195"),
    BonusCertificate("DAX", 19500, 15000, exp_1y, ratio=0.01, cap=20000, isin="DE000CBONUS"),
    KnockOut("DAX", "call", 16000, 16000, exp_6m, ratio=0.01, isin="DE000TURBO16K"),
    KnockOut("DAX", "call", 16000, 16000, None, ratio=0.01, isin="DE000OETURBO"),
    KnockOut("DAX", "call", 16000, 16500, None, ratio=0.01, isin="DE000MINI16K"),
    KnockOut("DAX", "put", 20000, 19500, None, ratio=0.01, isin="DE000MINIP20K"),
    FactorCertificate("DAX", 4, "long", 10.0, 18000, isin="DE000FAKTOR4L"),
]
print("\nBook valuation (closed form):")
print(price_book(book, mkt).set_index("isin"))

# --- 3. Analytic vs Monte Carlo on the barrier products ----------------------------------
mc = MonteCarloEngine(n_paths=200_000, seed=1)
print("\nAnalytic vs Monte Carlo (barrier products):")
for inst in book:
    if isinstance(inst, (BonusCertificate, KnockOut)) and inst.expiry is not None:
        a, m = price(inst, mkt), price(inst, mkt, mc)
        z = (m.pv - a.pv) / m.std_err
        print(
            f"  {inst.isin:14s} analytic={a.pv:9.4f}  mc={m.pv:9.4f} ± {m.std_err:.4f}  z={z:+.2f}"
        )

# --- 4. Greeks: closed form vs bump-and-revalue -------------------------------------------
w = book[0]
print(f"\nGreeks for {w.isin} (the SVI surface is sticky-moneyness: bumping spot or rate")
print("also moves the vol at a fixed strike, so bump delta/rho include the smile dynamics):")
ana = price(w, mkt).greeks
num = bump_greeks(w, mkt, AnalyticEngine())
flat = Market(today, spot=18000.0, rate=0.03, vol=FlatVol(float(mkt.vol_at(w.strike, T6))))
num_flat = bump_greeks(w, flat, AnalyticEngine())
print(f"  {'':6s} {'analytic (sticky-strike)':>26s} {'bump, SVI':>12s} {'bump, flat vol':>15s}")
for g in ("delta", "gamma", "vega", "theta", "rho"):
    print(f"  {g:6s} {ana[g]:26.6f} {num[g]:12.6f} {num_flat[g]:15.6f}")

# --- 5. Daily lifecycle: roll open-end Knock-Outs overnight --------------------------------
print("\nOvernight roll of open-end Knock-Outs (€STR 3.5%, weekend = 3 days):")
ref_rate = 0.035
for inst in book:
    if isinstance(inst, KnockOut) and inst.is_open_end:
        rolled = roll_knockout(inst, ref_rate, days=3, round_to=2)
        print(
            f"  {inst.isin:14s} {inst.kind:15s} strike {inst.strike:,.2f} -> {rolled.strike:,.2f}"
            f"   barrier {inst.barrier:,.2f} -> {rolled.barrier:,.2f}"
        )
mini = book[7]
mini_rolled = adjust_stop_loss(roll_knockout(mini, ref_rate, days=30), buffer=0.03, round_to=0)
print(f"  monthly Stop-Loss reset {mini.isin}: {mini.barrier:,.0f} -> {mini_rolled.barrier:,.0f}")

# --- 6. Faktor-Zertifikat: volatility drag -------------------------------------------------
print("\nFaktor 4x long, underlying -10% then back to start:")
cert_ret, naive_ret = volatility_drag([-0.10, 1 / 0.9 - 1], factor=4)
print(f"  naive 4x buy-and-hold: {naive_ret:+.2%}   Faktor-Zertifikat: {cert_ret:+.2%}")
rng = np.random.default_rng(0)
rets = rng.normal(0, 0.18 / np.sqrt(252), size=252)  # one flat, 18%-vol year
cert_ret, naive_ret = volatility_drag(rets, factor=4)
print(
    f"  one simulated year (underlying {np.prod(1 + rets) - 1:+.2%}):"
    f" naive {naive_ret:+.2%}   Faktor {cert_ret:+.2%}"
)
res = price(book[-1], mkt, MonteCarloEngine(n_paths=50_000, seed=2))
print(
    f"  1y risk-neutral MC: mean {res.pv:.2f}, median {res.details['median']:.2f},"
    f" P(loss) {res.details['prob_loss']:.0%}"
)

# --- 7. Same book tomorrow, spot -2% ------------------------------------------------------
tomorrow = Market(today + timedelta(days=1), spot=17640.0, rate=0.03, vol=surface)
pnl = price_book(book, tomorrow)["pv"].to_numpy() - price_book(book, mkt)["pv"].to_numpy()
print("\nP&L per unit if spot drops 2% overnight:")
for inst, p in zip(book, pnl, strict=True):
    print(f"  {inst.isin:14s} {p:+8.4f}")
