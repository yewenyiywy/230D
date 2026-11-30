"""OptionMetrics IvyDB adapter (end-of-day SPX / SPXW / XSP options via WRDS).

Input is the ``opprcd`` option price table exported from WRDS (CSV or a DataFrame).
Columns used: ``date, exdate, cp_flag, strike_price, best_bid, best_offer, volume,
open_interest, optionid, symbol, am_settlement``.

Conventions handled here:
  * ``strike_price`` is the strike times 1000.
  * The option root (SPX, SPXW, XSP) is the first word of ``symbol`` and is kept in the
    instrument id (``om:SPXW:<optionid>``) so a pair config can pick one root.
  * XSP is written on one tenth of the S&P 500. To hedge S&P contracts with it, its strikes
    are expressed in S&P points (x10) and its multiplier becomes 100 / 10 = 10, so one XSP
    contract has one tenth the exposure of an SPX contract.
  * ``am_settlement = 1``: settles on the special opening quotation of ``exdate``;
    ``0``: settles on the 4pm close (SPXW dailies, XSP).
  * Quotes are end-of-day, stamped at 16:00 New York time on ``date``.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, time
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from derivkit.adapters.base import Adapter, Tables
from derivkit.core.instruments import AssetClass, Instrument, SettlementKind, SettlementRule
from derivkit.core.payoffs import OptionType, Vanilla

NY = ZoneInfo("America/New_York")
CLOSE = time(16, 0)
OPEN = time(9, 30)

# Root -> factor that converts its strikes to points of ``underlying_id``.
INDEX_SCALE = {"XSP": 10.0}

PM_RULE = SettlementRule(SettlementKind.CLOSE, "sp_dji:spx_close")
AM_RULE = SettlementRule(SettlementKind.OPEN_QUOTATION, "cboe:spx_soq")


def _ny(day: Any, at: time) -> datetime:
    d = pd.Timestamp(day).date()
    return datetime.combine(d, at, tzinfo=NY)


class OptionMetricsAdapter(Adapter):
    venue = "cboe"

    def __init__(self, underlying_id: str = "SPX", multiplier: float = 100.0):
        self.underlying_id = underlying_id
        self.multiplier = multiplier

    def normalize(self, raw: dict[str, Any]) -> Tables:
        """``raw["opprcd"]``: DataFrame (or path to CSV) of IvyDB option prices."""
        src = raw["opprcd"]
        df = pd.read_csv(src) if isinstance(src, str) else src.copy()
        df = df.drop_duplicates(subset=["optionid", "date"])

        instruments = [
            self.instrument(r) for r in df.drop_duplicates(subset=["optionid"]).to_dict("records")
        ]
        quotes = pd.DataFrame(
            {
                "ts_utc": [_ny(d, CLOSE) for d in df["date"]],
                "instrument_id": [self.instrument_id(r) for r in df.to_dict("records")],
                "bid": df["best_bid"].astype(float),
                "ask": df["best_offer"].astype(float),
                "bid_size": float("nan"),
                "ask_size": float("nan"),
                "source": "optionmetrics:opprcd",
                "synchronised": False,
            }
        )
        quotes["ts_utc"] = pd.to_datetime(quotes["ts_utc"], utc=True)
        tables = Tables(instruments=self.instruments_frame(instruments), quotes=quotes)
        return tables.validated()

    @staticmethod
    def root(row: Mapping[Any, Any]) -> str | None:
        symbol = row.get("symbol")
        if not isinstance(symbol, str) or not symbol.strip():
            return None
        return symbol.split()[0].upper()

    def instrument_id(self, row: Mapping[Any, Any]) -> str:
        root = self.root(row)
        return f"om:{root}:{row['optionid']}" if root else f"om:{row['optionid']}"

    def instrument(self, row: Mapping[Any, Any]) -> Instrument:
        am = int(row.get("am_settlement", 0) or 0) == 1
        scale = INDEX_SCALE.get(self.root(row) or "", 1.0)
        expiry = _ny(row["exdate"], OPEN if am else CLOSE).astimezone(ZoneInfo("UTC"))
        opt = OptionType.CALL if str(row["cp_flag"]).upper() == "C" else OptionType.PUT
        return Instrument(
            instrument_id=self.instrument_id(row),
            venue=self.venue,
            underlying_id=self.underlying_id,
            asset_class=AssetClass.INDEX,
            payoff=Vanilla(opt, float(row["strike_price"]) / 1000.0 * scale),
            expiry_utc=expiry,
            settlement=AM_RULE if am else PM_RULE,
            multiplier=self.multiplier / scale,
        )
