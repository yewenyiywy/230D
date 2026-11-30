"""Settlement basis: how far the target's settlement price can sit from the hedge's.

Kalshi's BTC contracts settle on a 60-second trimmed mean of CF Benchmarks' BRTI; Deribit
options settle on a 30-minute TWAP of Deribit's index. For each expiry where both prices
are known, the basis is the absolute difference. A high quantile of past differences is the
allowance: a spread hedge of width w can lose up to basis / w per contract from it.

Only settlements before the decision period may be used, or the estimate looks ahead.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BasisEstimate:
    quantile: float
    value: float  # underlying price units
    n_expiries: int
    median: float
    max: float


def matched_settlements(
    settlements: pd.DataFrame,
    instruments: pd.DataFrame,
    target_venue: str,
    hedge_venue: str,
    tolerance_s: float = 60.0,
) -> pd.DataFrame:
    """One row per expiry with both settlement prices: expiry, s_target, s_hedge."""
    j = settlements.merge(
        instruments[["instrument_id", "venue", "expiry_utc", "underlying_id"]], on="instrument_id"
    ).dropna(subset=["underlying_settlement_price"])
    if j.empty:
        return pd.DataFrame(columns=["expiry_utc", "underlying_id", "s_target", "s_hedge"])

    def by_expiry(venue: str) -> pd.DataFrame:
        side = j[j["venue"] == venue]
        return (
            side.groupby(["expiry_utc", "underlying_id"])["underlying_settlement_price"]
            .first()
            .reset_index()
            .sort_values("expiry_utc")
        )

    tgt, hdg = by_expiry(target_venue), by_expiry(hedge_venue)
    if tgt.empty or hdg.empty:
        return pd.DataFrame(columns=["expiry_utc", "underlying_id", "s_target", "s_hedge"])
    merged = pd.merge_asof(
        tgt.rename(columns={"underlying_settlement_price": "s_target"}),
        hdg.rename(
            columns={"underlying_settlement_price": "s_hedge", "expiry_utc": "hedge_expiry"}
        ),
        left_on="expiry_utc",
        right_on="hedge_expiry",
        by="underlying_id",
        direction="nearest",
        tolerance=pd.Timedelta(seconds=tolerance_s),
    ).dropna(subset=["s_hedge"])
    return merged[["expiry_utc", "underlying_id", "s_target", "s_hedge"]].reset_index(drop=True)


def estimate_basis(
    settlements: pd.DataFrame,
    instruments: pd.DataFrame,
    target_venue: str,
    hedge_venue: str,
    before: pd.Timestamp | None = None,
    quantile: float = 0.95,
    min_expiries: int = 10,
) -> BasisEstimate:
    """Quantile of |S_target - S_hedge| over matched expiries strictly before ``before``."""
    m = matched_settlements(settlements, instruments, target_venue, hedge_venue)
    if before is not None:
        m = m[m["expiry_utc"] < before]
    if len(m) < min_expiries:
        raise ValueError(
            f"only {len(m)} expiries with both settlement prices (need {min_expiries}); "
            "collect more history or set basis_price by hand"
        )
    diff = (m["s_target"] - m["s_hedge"]).abs().to_numpy(float)
    return BasisEstimate(
        quantile=quantile,
        value=float(np.quantile(diff, quantile)),
        n_expiries=len(m),
        median=float(np.median(diff)),
        max=float(diff.max()),
    )
