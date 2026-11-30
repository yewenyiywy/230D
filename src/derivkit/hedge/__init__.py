"""Hedges held against target positions: static spreads held to expiry, or a dynamic delta
hedge in the underlying forward."""

from derivkit.hedge.delta import DeltaHedgeResult, SmileModel, simulate
from derivkit.hedge.static import Hedge, Leg, bound_hedge, replicating_hedge, straddling_spread

__all__ = [
    "DeltaHedgeResult",
    "Hedge",
    "Leg",
    "SmileModel",
    "bound_hedge",
    "replicating_hedge",
    "simulate",
    "straddling_spread",
]
