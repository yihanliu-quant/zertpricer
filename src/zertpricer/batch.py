"""Batch (book-level) pricing.

Issuers quote tens of thousands of products on the same underlying. For the
closed-form engine, homogeneous groups (all warrants, all discounts, all
knock-outs with expiry) are priced in one vectorised NumPy call instead of
a Python loop; everything else falls back to per-instrument pricing.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .analytic import barrier_price, bs_greeks, bs_price
from .engines.analytic_engine import AnalyticEngine
from .engines.base import PricingEngine
from .greeks import bump_greeks
from .instruments import DiscountCertificate, Instrument, KnockOut, Warrant
from .market import Market

_COLS = ["isin", "product_type", "underlying", "pv", "delta", "gamma", "vega", "theta", "rho"]


def _rows_warrants(ws: list[Warrant], mkt: Market) -> list[dict]:
    T = np.array([mkt.tau(w.expiry) for w in ws])
    K = np.array([w.strike for w in ws])
    cp = np.array([w.cp for w in ws])
    ratio = np.array([w.ratio for w in ws])
    sigma = mkt.vol_at(K, T)
    args = (mkt.spot, K, T, mkt.rate, mkt.div_yield, sigma, cp)
    pv = np.atleast_1d(bs_price(*args)) * ratio
    g = {k: np.atleast_1d(v) * ratio for k, v in bs_greeks(*args).items()}
    return [
        dict(
            isin=w.isin,
            product_type=w.product_type,
            underlying=w.underlying,
            pv=pv[i],
            **{k: g[k][i] for k in g},
        )
        for i, w in enumerate(ws)
    ]


def _rows_discounts(ds: list[DiscountCertificate], mkt: Market) -> list[dict]:
    T = np.array([mkt.tau(d.expiry) for d in ds])
    cap = np.array([d.cap for d in ds])
    ratio = np.array([d.ratio for d in ds])
    sigma = mkt.vol_at(cap, T)
    args = (mkt.spot, cap, T, mkt.rate, mkt.div_yield, sigma, 1)
    eq = np.exp(-mkt.div_yield * T)
    call = np.atleast_1d(bs_price(*args))
    g = {k: np.atleast_1d(v) for k, v in bs_greeks(*args).items()}
    pv = (mkt.spot * eq - call) * ratio
    return [
        dict(
            isin=d.isin,
            product_type=d.product_type,
            underlying=d.underlying,
            pv=pv[i],
            delta=(eq[i] - g["delta"][i]) * ratio[i],
            gamma=-g["gamma"][i] * ratio[i],
            vega=-g["vega"][i] * ratio[i],
            theta=(mkt.div_yield * mkt.spot * eq[i] - g["theta"][i]) * ratio[i],
            rho=-g["rho"][i] * ratio[i],
        )
        for i, d in enumerate(ds)
    ]


def _rows_knockouts(kos: list[KnockOut], mkt: Market) -> list[dict]:
    """Vectorised per (cp) group; open-end products use intrinsic value."""
    rows = []
    S = mkt.spot
    for cp in (1, -1):
        grp = [k for k in kos if k.cp == cp]  # close-monitored Minis with expiry go to the engine
        if not grp:
            continue
        direction = "down" if cp > 0 else "up"
        open_end = np.array([k.is_open_end for k in grp])
        K = np.array([k.strike for k in grp])
        H = np.array([k.barrier for k in grp])
        ratio = np.array([k.ratio for k in grp])
        R = np.array([k.knockout_rebate for k in grp])
        T = np.array([mkt.tau(k.expiry) if not k.is_open_end else 1.0 for k in grp])
        sigma = mkt.vol_at(K, T)
        with_expiry = np.atleast_1d(
            barrier_price(S, K, H, T, mkt.rate, mkt.div_yield, sigma, cp, direction, "out", R)
        )
        knocked = (S <= H) if cp > 0 else (S >= H)
        intrinsic = np.where(knocked, R, np.maximum(cp * (S - K), 0.0))
        pv = np.where(open_end, intrinsic, with_expiry) * ratio
        for i, k in enumerate(grp):
            if open_end[i]:
                g = dict(
                    delta=0.0 if knocked[i] else cp * ratio[i],
                    gamma=0.0,
                    vega=0.0,
                    theta=0.0,
                    rho=0.0,
                )
            else:
                g = bump_greeks(k, mkt, AnalyticEngine())  # no closed-form barrier greeks
            rows.append(
                dict(
                    isin=k.isin, product_type=k.product_type, underlying=k.underlying, pv=pv[i], **g
                )
            )
    return rows


def price_book(
    book: Sequence[Instrument],
    mkt: Market,
    engine: PricingEngine | None = None,
    greeks: str = "auto",
) -> pd.DataFrame:
    """Price a list of instruments; returns one row per instrument in input order.

    greeks : "auto"  - closed-form where the engine provides them, bump-and-revalue otherwise
             "bump"  - always bump-and-revalue with ``engine`` (consistent, slower)
             "none"  - prices only
    """
    if greeks not in ("auto", "bump", "none"):
        raise ValueError("greeks must be 'auto', 'bump' or 'none'")
    engine = engine or AnalyticEngine()
    rows: dict[int, dict] = {}
    vectorised = type(engine) is AnalyticEngine and greeks != "bump"
    if vectorised:
        groups = {
            Warrant: _rows_warrants,
            DiscountCertificate: _rows_discounts,
            KnockOut: _rows_knockouts,
        }
        for typ, fn in groups.items():
            idx = [
                i
                for i, inst in enumerate(book)
                if type(inst) is typ
                and not (typ is KnockOut and inst.barrier_monitoring == "close" and inst.expiry)
            ]
            if idx:
                for i, row in zip(idx, fn([book[i] for i in idx], mkt), strict=True):
                    rows[i] = row
    for i, inst in enumerate(book):
        if i in rows:
            continue
        res = engine.price(inst, mkt)
        g = dict(res.greeks) if greeks == "auto" else {}
        if greeks == "bump" or (greeks == "auto" and not g):
            g = bump_greeks(inst, mkt, engine)
        rows[i] = dict(
            isin=inst.isin,
            product_type=inst.product_type,
            underlying=inst.underlying,
            pv=res.pv,
            **{k: g.get(k, np.nan) for k in ("delta", "gamma", "vega", "theta", "rho")},
        )
    df = pd.DataFrame([rows[i] for i in range(len(book))], columns=_COLS)
    if greeks == "none":
        df[["delta", "gamma", "vega", "theta", "rho"]] = np.nan
    return df
