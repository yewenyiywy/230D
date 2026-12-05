# Exchange-Traded Options and Prediction-Market Prices

**Evidence from Bitcoin digitals, S&P 500 index contracts, and crypto return rankings**

MFE 230D research project · December 2026

## Abstract

We study how exchange-traded options inform valuations for $1 prediction-market contracts. We distinguish numerical error, settlement mismatch, and uncertainty about the joint distribution. In a controlled simulation of 1-, 10-, and 100-asset payoffs, an independently specified deep backward stochastic differential equation (Deep BSDE) solver reproduces analytical or Monte Carlo references. For the 100-asset digital, its mean absolute price error is 0.10¢ and direct terminal Monte Carlo is faster. We then price 154 Kalshi Bitcoin thresholds from Deribit option snapshots, 93 additional Bitcoin contracts from option trades, and 224 Kalshi S&P 500 contracts from PM-settled SPXW options. On holdout threshold quotes, mean absolute midpoint errors are 2.35¢ for the Bitcoin smile model and 0.70¢ for the S&P 500 smile model. The corresponding median call-spread bands are 100¢ and 9¢, and all eligible bid/ask intervals overlap their bands. The venue-specific Bitcoin settlement definitions change five realized payouts in the snapshot sample. A hypothetical BTC–ETH digital shows substantial correlation sensitivity. In seven listed Polymarket crypto rankings, a hybrid model and the observed-leader rule both select zero of four holdout winners five days out and all four six hours out. Sparse trading and small holdouts limit inference about pricing and execution.

**Keywords** · Digital options, prediction markets, implied distributions, static replication, Deep BSDE, basket dependence

## 1. Introduction

A threshold contract pays $1 if its reference value ends above a specified level. Its payoff matches a European cash-or-nothing call when the reference, observation time, and settlement rules coincide. Listed call prices can therefore supply a benchmark with direct financial interpretation. An index digital inherits the market’s pricing of the constituent basket through index options. A crypto ranking contract requires a joint distribution of the individual assets even when options reveal some marginal distributions.

We use three experiments to identify distinct sources of error. First, a simulated diffusion gives a known model against which to test the numerical solver. Second, we compare option-implied prices with actual threshold and range quotes and independently resolve the cash payouts. Third, we vary the dependence assumption for a two-asset digital and evaluate a joint model on listed eight-asset ranking events. The distinction between matching a venue’s quote and predicting one realized outcome runs throughout. [Zhou (2025)](https://ssrn.com/abstract=5846680) · [Han, Jentzen and E (2018)](https://www.pnas.org/doi/10.1073/pnas.1718942115)

<!-- pagebreak -->

## 2. Data and Methods

### 2.1 Single-reference digitals and range contracts

For a terminal reference value S and strike K, the digital pays 1{S > K}. If the call-price curve C is differentiable in K, its digital value is −∂C/∂K. Under flat-volatility Black–76 the same value is D Φ(d₂), where D is the discount factor, d₂ = [log(F/K) − σ²T/2] / (σ√T), F is the forward and T is time to expiry. We use D = 1 over the short empirical horizons. A range is valued by differencing the lower and upper threshold digitals. For quoted bounds we use the contract’s threshold convention and reference tick size. Strike derivatives of fitted SVI call prices account for the implied volatility smile. Call spreads form ramp payoffs that bound digitals conditional on shared settlement. Their costs use the appropriate bid or ask on each leg. [Breeden and Litzenberger (1978)](https://doi.org/10.1086/296025) · [Gatheral and Jacquier (2014)](https://arxiv.org/abs/1204.0646)

For BTC we take Deribit inverse option snapshots immediately before 07:30 UTC for expiry at 08:00 UTC. The primary calibration uses the reported forward and mark implied volatilities. The independent print-based sample uses near-expiry option IV and the last eligible trade-time index. Kalshi quotes are held out from calibration. The relevant Kalshi contracts settle on a 60-second BRTI mean, while Deribit settles using a 30-minute average on a different index. A separate specification shifts the digital threshold using earlier observed venue differences over a 180-day window. [Kalshi crypto settlements](https://help.kalshi.com/en/articles/13823838-crypto-markets) · [Tardis replay API](https://docs.tardis.dev/api/http-api-reference) · [Deribit inverse options](https://support.deribit.com/hc/en-us/articles/31424939096093-Inverse-Options)

For the S&P 500, we match a pinned archive of PM-settled SPXW chains to Kalshi closing contracts on the same day. We use the quote timestamp carried in the data. The preceding Kalshi quote candle can be up to 30 minutes before the matching minute. The chain gives the forward via near-money put–call parity and volatility from out-of-the-money option mids. We reconcile Kalshi’s realized close and payouts with the official S&P 500 close published through FRED. The archive supplies a chain timestamp, while per-leg timestamps and execution data are unavailable. [Cboe contract terms](https://www.cboe.com/tradable-products/sp-500/spx-options/spx-specifications/) · [SPX archive](https://github.com/navnoorthapar/vol-system-dashboard/tree/52cffed502939ec22099d2f9eb00a226773ccd72/data_store/options/cboe) · [FRED SP500](https://fred.stlouisfed.org/series/SP500)

### 2.2 Basket and ranking contracts

For BTC–ETH we use the option-implied flat volatilities and forwards as lognormal marginals, link the two shocks with a Gaussian copula, and vary correlation. We run 250,000 paired draws per case with common random numbers. For Polymarket we condition on the weekly returns accrued by each decision time and simulate 160,000 joint terminal draws. The historical model fits 28 days of hourly returns. The hybrid substitutes qualifying Deribit trade IV for BTC or ETH and uses the same 75% historical correlation plus 25% identity estimator. The other six coins retain historical volatilities. Settlement uses Binance spot for seven coins, the HYPEUSDT perpetual for Hyperliquid, the specified two-decimal return comparison, and the alphabetical tiebreak. [Binance public data](https://github.com/binance/binance-public-data) · [Polymarket event](https://polymarket.com/event/best-performing-coin-week-of-november-9-2026)

Threshold and range metrics average within expiry date, then across dates. The BTC holdout starts September 1 and the SPX holdout starts November 9, 2026. Ranking scores weight each week equally, with weeks starting November 2 and later held out. Midpoint MAE measures quote agreement. The Brier score measures squared distance from realized outcomes, summed across the eight mutually exclusive outcomes for rankings.

<!-- pagebreak -->

## 3. Controlled Solver Benchmark

We reproduce Zhou’s normalized diffusion settings with a starting price and strike of 100, maturity of one year, and a 5% risk-free rate. The 10-asset basket has volatility 20% and equicorrelation 0.3. The 100-asset basket has correlation 0.2 and volatility σ(t) = 0.20 + 0.05 sin(2πt). We use the arithmetic-average call and introduce a $1 digital with the same threshold. Black–Scholes provides the one-dimensional reference. Exact terminal simulation with 500,000 independent antithetic pairs provides the basket references. [Zhou (2025), equations 7–8 and table 4](https://ssrn.com/abstract=5846680)

We represent the discounted payoff as the initial value plus a discretized stochastic integral. The loss is the mean squared terminal error. A time-conditioned symmetric network supplies the controls for the common and idiosyncratic Brownian shocks. We use 40 time steps in one dimension, 50 otherwise, and 400 optimization steps per run with batches of 128 and three fixed seeds. The implementation follows the terminal-loss approach. Zhou also describes a PDE-residual loss and reports multiple configurations, so the benchmark is an independent numerical reproduction. [Han, Jentzen and E (2018)](https://www.pnas.org/doi/10.1073/pnas.1718942115)

Table 1. Reference value and mean terminal-loss fit across three seeds. Units are dollars per payoff unit.

| Payoff | Assets | Reference | Mean fit | Mean absolute error |
| --- | --- | --- | --- | --- |
| Call | 1 | 10.45058 | 10.45683 | 0.01278 |
| Digital | 1 | 0.53232 | 0.53264 | 0.00260 |
| Call | 10 | 7.56277 | 7.55772 | 0.00505 |
| Digital | 10 | 0.60586 | 0.60425 | 0.00161 |
| Call | 100 | 6.55308 | 6.55064 | 0.00929 |
| Digital | 100 | 0.65550 | 0.65511 | 0.00098 |

![Solver error by payoff, basket size and training seed](figures/solver_benchmarks.png)

Figure 1. Each point is a training seed. Errors use the exact or simulation reference from Table 1. For the 100-asset digital the average fit took 106 seconds per seed and the direct Monte Carlo reference took 1.32 seconds on the same CPU.

For empirical pricing, a separate monotone network learns the normalized flat-volatility digital curve under Brownian dynamics. Its mean absolute difference from the exact CDF is 0.43¢ over d₂ in [−4, 4]. We apply the trained curve to empirical d₂ values. It shares the Black–76 inputs and tests approximation error under a common model.

<!-- pagebreak -->

## 4. Empirical Results for Kalshi

The matched BTC sample has 154 contracts on ten dates, with 85 two-sided comparisons. On the 27 holdout comparisons across three dates, Black–76, Deep BSDE and SVI are within 2.39¢, 2.20¢ and 2.35¢ of the midpoint, respectively. The basis mixture gives 3.53¢. Changing the reference from Kalshi’s settlement to Deribit’s would flip five of 154 payouts, including two in the holdout. The median holdout band is 100¢. In the 93-contract supplemental trade sample over 31 additional dates, the holdout midpoint MAE is 9.65¢ over 15 contracts on five dates, with a median input age of 229 seconds.

All 224 SPX contract outcomes and index closes reconcile with the official close. The 66 two-sided holdout thresholds have a median quote lag of 11 seconds and a 9¢ median call-spread band. SVI is closest to the threshold midpoint at 0.70¢. Black–76 is closest for ranges at 1.60¢. Across all 176 comparable SPX quotes and 85 comparable BTC quotes, every bid/ask interval overlaps its respective call-spread band. The difference in band width is descriptive because maturity, strike spacing and liquidity also differ.

Table 2. Holdout midpoint MAE in cents per $1. Each quote count refers to the comparison subset.

| Contract group | Quotes / dates | Black–76 | Deep BSDE | SVI |
| --- | --- | --- | --- | --- |
| Kalshi BTC thresholds | 27 / 3 | 2.39¢ | 2.20¢ | 2.35¢ |
| Kalshi SPX thresholds | 66 / 6 | 2.95¢ | 2.76¢ | 0.70¢ |
| Kalshi SPX ranges | 26 / 6 | 1.60¢ | 1.63¢ | 2.63¢ |

![Holdout midpoint errors by model and prediction-market contract group](figures/market_quote_errors.png)

Figure 2. Midpoint agreement varies with the payoff. The Deep BSDE curve approximates flat-volatility Black–76. The smile gains on SPX thresholds do not carry over to SPX ranges.

Midpoint fit and outcome accuracy differ. On the SPX threshold holdout, SVI’s Brier score is 0.3543, compared with 0.3234 for Black–76 and 0.3519 for Kalshi midpoints. With a short date holdout and dependent strikes, these estimates offer limited evidence of a persistent ranking.

<!-- pagebreak -->

## 5. Dependence and Crypto Rankings

On December 1, the hypothetical $1 equal-weight BTC–ETH digital for an average return above +0.20% ranges from 8.26¢ to 23.41¢ as the assumed correlation moves from −0.50 to +0.90. For a zero threshold, the average-return digital varies from 47.82¢ to 48.78¢, while the price of requiring both assets to rise spans 15.53¢ to 41.66¢. Contract design determines how much the unobserved joint law can matter.

![BTC–ETH digital value against assumed correlation for three thresholds](figures/basket_dependence.png)

Figure 3. Option-implied flat marginal parameters stay fixed across scenarios. Correlation changes the +0.20% digital more than the at-the-money average-return digital in this snapshot.

The model produces prices for all eight outcomes in each of seven settled Polymarket weeks. Every independently reconstructed winning coin matches the payout. In the four-week holdout, both the hybrid model and the current-leader baseline pick 0/4 winners five days out and 4/4 six hours out. The historical-volatility specification records slightly better Brier scores at both horizons. The CLOB observations fail the complete-ladder consistency screen. Six qualifying trade comparisons across two weeks remain at the six-hour cutoff, including one holdout comparison.

![Holdout multiclass Brier scores for historical, hybrid, and uniform ranking models](figures/ranking_holdout.png)

Figure 4. Lower Brier scores indicate closer agreement with realized winners. The two volatility specifications deliver nearly identical scores within each horizon. At six hours, the gains over the uniform baseline coincide with agreement with the current leader.

<!-- pagebreak -->

## 6. Discussion and Conclusion

The synthetic and empirical components answer different questions. With dynamics fixed, the neural solver recovers the call and digital references, while direct simulation gives faster terminal prices. In contemporaneous market comparisons, implied volatility skew can improve threshold quote agreement. A close indicative price alone says little about attainable hedge costs. The 100¢ BTC bands and 9¢ SPX bands show the practical importance of the available strikes and observed bid/ask spreads.

Matching nominal expiry also leaves settlement risk. BTC contracts quote a reference that differs from the Deribit delivery statistic, and the observed payout flips confirm that the difference can be material around a threshold. The SPX sample shares the official index close, but archival timestamps do not establish synchronously fillable legs. We observe no disjoint intervals in either sample and have no execution evidence.

The ranking exercise highlights a separate identification issue. Marginal data and simulated terminal paths yield a conditional valuation. The dependence matrix, limited option coverage beyond BTC and ETH, and sparse prediction-market liquidity remain binding constraints. The last-six-hour forecasts mostly reflect returns already realized. Larger date samples, tighter synchronization and exposure-specific joint calibration would allow stronger comparisons.

## Reproducibility and data availability

The repository contains the independent solver, market collectors, point-in-time filters, result summaries, publication figures and tests. Raw and row-level source market records are collected locally. The saved aggregate results and simulated output are sufficient to render this paper offline. Input hashes and source revisions accompany the collectors so a rerun can distinguish a changed archive from a changed model.

## References

- [Breeden, D. T., and Litzenberger, R. H. (1978). Prices of state-contingent claims implicit in option prices. Journal of Business, 51(4), 621–651.](https://doi.org/10.1086/296025)
- [Gatheral, J., and Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces. Quantitative Finance, 14(1), 59–71.](https://arxiv.org/abs/1204.0646)
- [Han, J., Jentzen, A., and E, W. (2018). Solving high-dimensional partial differential equations using deep learning. PNAS, 115(34), 8505–8510.](https://www.pnas.org/doi/10.1073/pnas.1718942115)
- [Zhou, B. (2025). A Deep Learning Approach for Solving High-Dimensional Pricing and Risk Decision Models. SSRN working paper.](https://ssrn.com/abstract=5846680)
- [Kalshi historical data](https://docs.kalshi.com/getting_started/historical_data) · [Deribit historical trades](https://docs.deribit.com/api-reference/market-data/public-get_last_trades_by_currency_and_time) · [Polymarket Data API](https://docs.polymarket.com/migrate/data-api-v1-to-v2)
