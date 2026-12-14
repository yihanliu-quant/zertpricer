"""Pricing engine base class and handler registry.

An engine is a *strategy* for valuing instruments. Handlers are registered
per (engine class, instrument type) so that adding a new product or a new
numerical method never touches existing code::

    class MyEngine(PricingEngine):
        name = "mine"

    @MyEngine.handles(Warrant)
    def _warrant(engine, inst, mkt) -> PricingResult: ...
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from ..instruments import Instrument
from ..market import Market


@dataclass
class PricingResult:
    pv: float
    greeks: dict[str, float] = field(default_factory=dict)
    std_err: float | None = None  # Monte Carlo standard error, if applicable
    details: dict = field(default_factory=dict)

    def __float__(self) -> float:
        return float(self.pv)


class NotSupported(NotImplementedError):
    pass


Handler = Callable[["PricingEngine", Instrument, Market], PricingResult]


class PricingEngine:
    name: str = "base"
    _handlers: dict[type, Handler]

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        cls._handlers = {}

    @classmethod
    def handles(cls, *types: type):
        def deco(fn: Handler) -> Handler:
            for t in types:
                cls._handlers[t] = fn
            return fn

        return deco

    @classmethod
    def supports(cls, inst_type: type) -> bool:
        return any(t in cls._handlers for t in inst_type.__mro__)

    def price(self, inst: Instrument, mkt: Market) -> PricingResult:
        for t in type(inst).__mro__:
            fn = self._handlers.get(t)
            if fn is not None:
                return fn(self, inst, mkt)
        raise NotSupported(f"{type(self).__name__} cannot price {type(inst).__name__}")
