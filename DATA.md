# Data and provenance

Source records are collected locally under `data/market_study` and `data/extensions`. The frozen research sample is identified by the manifests and checksums in [provenance](provenance/). The repository carries aggregate results, simulated model outputs, and acquisition code. All pricing times are UTC. The price of a YES share is in dollars per $1 payout. Deribit inverse option premiums are quoted in BTC or ETH and converted for analysis at the contemporaneous same-asset index. The original API payloads and the study's normalized data use different units.

## Monthly matched quote sample

The requested grid was the first UTC day of every month in 2025 and 2026. The grid follows the public archive's availability. Ten dates returned an exact 08:00 UTC Kalshi event and Deribit same-expiry observations. See `manifest.json` for attempted dates and statuses.

- **Kalshi.** `KXBTCD` event IDs are derived from 08:00 UTC in New York local time. The collector uses the live/archive cutoff, final market metadata, and the YES bid and ask closes of the minute ending at 07:30 UTC. It retains strictly above contracts that were open at 07:30 UTC and within 1.25% of the independent Deribit BTC index. Only historical quote candles enter comparisons. The final contract result and expiration value are used for evaluation. [Historical Data API](https://docs.kalshi.com/getting_started/historical_data)
- **Deribit via Tardis.** `panels/*.json` stores the latest observed native ticker message for each BTC/ETH inverse option expiring that morning, selected from the public UTC replay minute starting at 07:29. The file keeps the exchange timestamp, arrival timestamp, quotes, sizes, mark IV, underlying index, and underlying forward indicator. The SHA-256 recorded per day covers the complete decoded replay slice before filtering. The original full slices are substantially larger than the retained records. [Tardis HTTP replay](https://docs.tardis.dev/api/http-api-reference) · [Deribit coverage](https://docs.tardis.dev/historical-data-details/deribit)
- **Settlements.** `deribit_delivery.json` contains official BTC/ETH daily delivery prices. `basis_history.json` contains weekly BTC settlement pairs starting December 2025, with separate sample coverage statuses. Each successful row lists the Kalshi ticker and settlement timestamp. In each prediction, the basis filter uses only previously settled observations with the same rule within the past 180 days. [Deribit delivery prices](https://docs.deribit.com/api-reference/market-data/public-get_delivery_prices)

## Expanded trade sample

`trade_panels/*.json` contains accepted dates from every fourth calendar day beginning February 2, 2026. First-of-month dates are excluded. For the 15 minutes leading up to 07:30 UTC the collector saves qualifying same-expiry near-money Deribit BTC option trades, with original timestamps, exchange IV, and trade-time index. It requires at least two distinct symbols and a recent index (within five minutes), then collects up to three Kalshi strikes nearest that index. Skips are recorded in the trade manifest. The archive reports prints, and the resulting exercise is indicative. [Historical Deribit trade method](https://docs.deribit.com/api-reference/market-data/public-get_last_trades_by_currency_and_time)

## Re-download

Run these from the repository root to populate the default input directories. A later download can differ from the frozen sample as source archives change.

```sh
python -m research.collect
python -m research.collect_basis --start 2025-12-01
python -m research.trade_panel --collect
```

Dates are selected by archive availability and the timing and liquidity filters. Multiple strikes on one date share a market move. The study groups metrics by expiry date, and the holdout starts on September 1, 2026.

## Listed S&P 500 and coin-ranking extensions

The frozen SPX panels contain the two-sided option fields from the pinned Cboe snapshot archive, recorded quote time, PM expiry, the preceding eligible Kalshi candle and the independent FRED closing index. The archive revision and original Parquet checksums are recorded. The collector selects up to 11 thresholds and five ranges around the prior close, restricted to contracts already open. A comparison candle can be up to 30 minutes before the cutoff. The model never uses the official closing price as an input.

The ranking panels retain the exact Polymarket rule and closing payout per market, relevant Binance hourly open/close records, Deribit option trade timestamps and IV, Polymarket archived observations, and public fill price/time/size/outcome fields. Wallet attributes are excluded. Market history extends to the latest evaluation cutoff in the file, and the scorer applies each horizon’s timestamp separately.

```sh
python -m research.extensions.collect_spx
python -m research.extensions.collect_rank
```

The public source archive vintages, input match rules and liquidity screens are documented in the [research paper](report/paper.md). The collectors require internet. The analyses run offline once the local files are present.
