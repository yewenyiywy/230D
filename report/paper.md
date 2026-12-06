# Deep BSDE Pricing with MLP and KAN Networks

**Benchmarks, Greeks, and an application to prediction-market digitals**

MFE 230D research project · Lex Qiu, Wenyi Ye, Aditya Aryan · December 2026

## Abstract

We compare a deep backward stochastic differential equation (Deep BSDE) solver with traditional pricing methods, using two networks of equal size inside the solver: a multi-layer perceptron (MLP) and a Kolmogorov–Arnold network (KAN). On calls and $1 digitals written on 1, 10 and 100 assets, both networks price within 0.4% of analytical or Monte Carlo references, and the price does not separate them. The delta does. With time-varying volatility in 100 dimensions, the delta read from the solver is about 20% too high after 400 training steps for both networks, although the price is within 0.4%. After 2,000 steps the KAN's error falls to 2–5% and the MLP's stays near 20%. The KAN also leaves less hedging error in eleven of twelve comparisons, and takes two to three and a half times as long to train. Direct Monte Carlo remains far faster than either network for these terminal payoffs. We then use the same pricing tools on real contracts: 154 Kalshi Bitcoin thresholds priced from Deribit options and 224 Kalshi S&P 500 contracts priced from SPXW options. A smile-consistent digital is within 0.70¢ of Kalshi's S&P 500 threshold midpoints on holdout dates, and every Kalshi bid/ask interval overlaps its call-spread band. Small holdouts and missing execution data limit inference about trading.

**Keywords** · Deep BSDE, Kolmogorov–Arnold networks, Greeks, digital options, static replication, prediction markets

## 1. Introduction

Closed forms and Monte Carlo simulation price most standard derivatives well. Pricing and hedging become harder when a payoff depends on many correlated assets, and neural solvers for the pricing equation have been proposed as a scalable alternative. Our research question is how Deep BSDE models with MLP and KAN networks compare with traditional methods in pricing accuracy, computational cost, scalability, and the accuracy of the hedge ratios they imply.

We answer it in two stages. Section 3 is a controlled benchmark where the model is known and exact references exist, so numerical error can be isolated and the two networks compared like for like. Sections 4 and 5 apply the pricing tools to prediction-market contracts, which are cash-or-nothing digitals, where the additional sources of error are settlement mismatch and uncertainty about the joint distribution. Our benchmark follows Zhou's settings; KAN and MLP networks inside a BSDE hedger were compared for basket options by Handal and Hirano, and we add digitals, time-varying volatility and an application to quoted contracts. [Han, Jentzen and E (2018)](https://www.pnas.org/doi/10.1073/pnas.1718942115) · [Zhou (2025)](https://ssrn.com/abstract=5846680) · [Liu et al. (2024)](https://arxiv.org/abs/2404.19756) · [Handal and Hirano (2026)](https://arxiv.org/abs/2601.11097)

## 2. Methods

### 2.1 The Deep BSDE solver

The discounted price of a European payoff is a martingale, so the discounted payoff equals the initial price plus a stochastic integral against the driving Brownian motions. The solver treats the initial price as a trainable number and the integrand as a network of time and the current prices. It simulates paths, accumulates the integral over 40 or 50 time steps, and minimises the mean squared gap to the discounted payoff. The fitted integrand is the hedge: at each step it equals delta times price times volatility. A symmetric design shares one network across assets and gives one control to the common shock and one to each idiosyncratic shock. [Han, Jentzen and E (2018)](https://www.pnas.org/doi/10.1073/pnas.1718942115)

### 2.2 Two networks of equal size

The MLP has two hidden layers of width 32 with SiLU activations (1,251 parameters in total). The KAN has two layers of width 10; every connection carries its own learnable function of one variable, a cubic B-spline on five intervals plus a SiLU term (1,213 parameters). Everything else is identical: loss, Adam optimiser with cosine decay, batch size 128, and ten seeds per case. [Liu et al. (2024)](https://arxiv.org/abs/2404.19756)

### 2.3 Benchmark cases and references

Calls and $1 digitals on the arithmetic average of 1, 10 and 100 assets, with strike and starting prices of 100, one year to expiry and a 5% rate. Volatility is 20% in the one- and ten-asset cases (correlation 0.3 for ten assets). The 100-asset case has correlation 0.2 and volatility 0.20 + 0.05 sin(2πt). Prices are checked against Black–Scholes in one dimension and Monte Carlo otherwise. [Zhou (2025), equations 7–8 and table 4](https://ssrn.com/abstract=5846680)

Delta is the sum of the per-asset deltas at time 0: the price change when every starting price rises by $1. The solver does not output it, so we read it from the first-step controls. Reference deltas are exact in one dimension. For baskets we condition on the idiosyncratic shocks, which makes the basket lognormal in the common shock and the delta closed-form inside the expectation; for the 100-asset call this gives 0.7211 against 0.7213 by bump-and-revalue.

## 3. Numerical Experiments

### 3.1 Prices do not separate the networks

Table 1. Mean absolute price error across ten seeds, as a percentage of the reference.

| Payoff, assets | Reference | MLP, 400 steps | KAN, 400 steps | MLP, 2,000 steps | KAN, 2,000 steps |
| --- | --- | --- | --- | --- | --- |
| Call, 1 | 10.4506 | 0.11% | 0.12% | 0.13% | 0.11% |
| Call, 10 | 7.5723 | 0.14% | 0.12% | 0.12% | 0.08% |
| Call, 100 | 6.5559 | 0.11% | 0.11% | 0.17% | 0.12% |
| Digital, 1 | 0.5323 | 0.24% | 0.19% | 0.15% | 0.11% |
| Digital, 10 | 0.6057 | 0.29% | 0.26% | 0.22% | 0.23% |
| Digital, 100 | 0.6555 | 0.35% | 0.34% | 0.18% | 0.20% |

Every error is below 0.4% and does not grow with dimension. Paired tests across seeds find no difference between the networks in ten of the twelve cells (Wilcoxon p > 0.05); in the other two the KAN is ahead by 0.03–0.04 percentage points. With the same seed both networks see the same simulated paths, and that sampling noise dominates the price.

### 3.2 Deltas and hedging error do

Table 2. Mean absolute delta error at time 0 across ten seeds, as a percentage of the reference delta.

| Payoff, assets | Reference delta | MLP, 400 steps | KAN, 400 steps | MLP, 2,000 steps | KAN, 2,000 steps |
| --- | --- | --- | --- | --- | --- |
| Call, 1 | 0.6368 | 0.7% | 0.5% | 0.5% | 0.8% |
| Call, 10 | 0.6814 | 0.9% | 0.7% | 0.7% | 0.7% |
| Call, 100 | 0.7211 | 22.6% | 19.1% | 19.4% | 2.2% |
| Digital, 1 | 0.0188 | 2.7% | 6.0% | 6.2% | 4.4% |
| Digital, 10 | 0.0293 | 1.9% | 3.3% | 6.1% | 1.9% |
| Digital, 100 | 0.0363 | 19.5% | 18.8% | 23.1% | 5.0% |

In the 100-asset cases the price is right and the delta is not: after 400 steps both networks overstate it by about 20% in every seed. Training five times longer leaves the MLP where it was (+19% for the call, +23% for the digital) and brings the KAN to within 2–5%, in all ten seeds for both payoffs (p = 0.002). Call deltas in one and ten dimensions are within 1% for both networks. Digital deltas are noisier, and at 400 steps the MLP is closer in the one- and ten-asset cases.

![Delta error and hedging error by case, network and training length](figures/kan_delta.png)

Figure 1. Left: delta error from Table 2. Right: standard deviation of the hedged payoff over the unhedged payoff on 4,096 held-out paths; lower is better.

Hedging error measures the control along whole paths. The KAN's hedged standard deviation is lower than the MLP's in eleven of twelve comparisons, significantly so in all but the ten-asset digital at 2,000 steps. At 2,000 steps the gap is 25% for the ten-asset call and 34% for the 100-asset call. Digitals remain hard for both: hedging removes 81–91% of a call's standard deviation but only 41–63% of a digital's, because the payoff jumps at the strike.

### 3.3 Cost and scaling

Training time grows with dimension for both networks, from 5 seconds to 29 seconds per 2,000-step fit for the MLP on a GPU and from 10 to 98 seconds for the KAN. The KAN is 1.9–3.5 times slower at equal steps. We did not run an equal-time comparison; in a single-seed check the MLP's 10-asset delta under time-varying volatility also converged, after 8,000 steps. Neither network competes with direct simulation for these payoffs: on one CPU, the 100-asset digital took 106 seconds to fit and 1.3 seconds to price by Monte Carlo with 500,000 antithetic pairs. A European payoff under known dynamics is a plain expectation, which is the case Monte Carlo handles best. The solver's advantage is the hedge it returns along every path, and nonlinear problems where the expectation is not available.

### 3.4 What the networks learned

![Learned delta against spot, KAN edge functions, and delta through time](figures/kan_interpret.png)

Figure 2. Top: one-asset delta against the spot price at two dates, with the exact Black–Scholes delta, and the KAN's first-layer functions of the price. Bottom: at-the-money delta through time for a ten-asset call with the 100-asset case's volatility path, after short and long training. One seed.

The solver's control can be inspected directly. In one dimension both networks recover the shape of the call delta. For the digital, whose delta is a narrowing bump at the strike, the KAN follows the peak near expiry (0.056 against an exact 0.063 at t = 0.9) and the MLP flattens it (0.044); the KAN's error over spots 85–120 is about a third of the MLP's. The KAN is rougher far from the strike, where few training paths go.

The bottom panels explain Table 2. After 400 steps the learned delta is too high where volatility is low and too low where it is high, for both networks: the control has not yet learned the volatility's time pattern, and the delta at time 0 inherits that error. The price is unaffected because it depends on the total variance, not its timing. A KAN connection is a function of one variable and can be plotted; here the first-layer functions of the price are smooth and nearly linear, so the curvature of the delta is built in the second layer. The plots show where the network puts its capacity; they do not yield a closed-form rule.

## 4. Application: Kalshi Digitals Priced from Listed Options

A Kalshi threshold contract pays $1 if its reference ends above a level, which is a cash-or-nothing call when reference, time and settlement rule coincide. Its value is −∂C/∂K, the strike derivative of the call price. We price it three ways: flat-volatility Black–76, the Deep BSDE digital curve (an MLP solver trained on the normalised problem, within 0.43¢ of the exact curve), and a smile-consistent digital from fitted SVI. Ranges are differences of thresholds. Call spreads at listed strikes, bought at the ask and sold at the bid, give a model-free band. [Breeden and Litzenberger (1978)](https://doi.org/10.1086/296025) · [Gatheral and Jacquier (2014)](https://arxiv.org/abs/1204.0646)

For BTC we use Deribit option snapshots just before 07:30 UTC for the 08:00 UTC expiry; Kalshi settles on a 60-second BRTI mean and Deribit on a 30-minute average of its own index. For the S&P 500 we match PM-settled SPXW chains to Kalshi contracts on the same close, with the forward from put–call parity. Kalshi quotes are never used in calibration. The BTC holdout starts September 1 and the SPX holdout November 9, 2026. [Kalshi crypto settlements](https://help.kalshi.com/en/articles/13823838-crypto-markets) · [Cboe contract terms](https://www.cboe.com/tradable-products/sp-500/spx-options/spx-specifications/) · [SPX archive](https://github.com/navnoorthapar/vol-system-dashboard/tree/52cffed502939ec22099d2f9eb00a226773ccd72/data_store/options/cboe)

Table 3. Holdout mean absolute error against Kalshi midpoints, in cents per $1.

| Contract group | Quotes / dates | Black–76 | Deep BSDE | SVI |
| --- | --- | --- | --- | --- |
| Kalshi BTC thresholds | 27 / 3 | 2.39¢ | 2.20¢ | 2.35¢ |
| Kalshi SPX thresholds | 66 / 6 | 2.95¢ | 2.76¢ | 0.70¢ |
| Kalshi SPX ranges | 26 / 6 | 1.60¢ | 1.63¢ | 2.63¢ |

![Holdout midpoint errors by model and prediction-market contract group](figures/market_quote_errors.png)

Figure 3. The Deep BSDE curve reproduces flat-volatility Black–76, as it should. The volatility smile matters for S&P 500 thresholds and not for ranges.

The network adds nothing here beyond the model it approximates; the gain comes from the smile. All 224 SPX outcomes reconcile with the official close, and the median call-spread band is 9¢ on SPX against 100¢ on BTC, where listed strikes are too coarse to bound a threshold. Across 176 SPX and 85 BTC two-sided quotes, every Kalshi bid/ask overlaps its band, so we observe no model-free arbitrage. Settlement matters: valuing BTC contracts on Deribit's reference would flip five of 154 payouts. Fit to quotes is not forecast accuracy: on SPX thresholds the Brier scores are 0.354 for SVI, 0.323 for Black–76 and 0.352 for Kalshi midpoints, on six dates.

## 5. Dependence

Multi-asset digitals need a joint distribution that single-asset options do not reveal. With option-implied lognormal marginals and a Gaussian copula, a hypothetical $1 BTC–ETH digital on an average return above +0.20% is worth 8.26¢ at correlation −0.50 and 23.41¢ at +0.90. At a zero threshold the same digital moves only from 47.82¢ to 48.78¢, while requiring both assets to rise spans 15.53¢ to 41.66¢.

![BTC–ETH digital value against assumed correlation for three thresholds](figures/basket_dependence.png)

Figure 4. Marginals stay fixed; only the assumed correlation changes.

We also priced seven settled Polymarket weekly rankings of eight coins by simulating joint returns. In the four holdout weeks the model and a pick-the-current-leader rule both chose 0 of 4 winners five days out and 4 of 4 six hours out, so the model added nothing measurable. Sparse trading left six usable price comparisons.

## 6. Discussion and Conclusion

On the four criteria of our question: both networks match traditional prices to within 0.4% in up to 100 dimensions; neither matches the cost of Monte Carlo for a terminal payoff; error does not grow with dimension, but training time does; and the hedge ratio is where the comparison is decided. An accurate price did not guarantee an accurate delta. Under time-varying volatility the KAN learned the control in fewer steps than the MLP and hedged better, at two to three and a half times the training time.

Several limits apply. The KAN used one configuration, and the comparison holds steps equal, not time. Deltas are checked at time 0 only; the hedged standard deviation is the only path-level measure. The interpretability plots use one seed. The benchmark payoffs are linear problems that favour Monte Carlo; a nonlinear case such as different borrowing and lending rates would test the solver where it has no simple competitor. In the market application, holdouts cover three to six dates, option timestamps do not prove that legs were fillable together, and the KAN has not been applied to the Kalshi panels.

## Reproducibility and data availability

The repository contains the solver, both networks, the benchmark runs (ten seeds, 400 and 2,000 steps, run on a Colab GPU), market collectors, result summaries, figures and tests. Raw market records are collected locally; saved aggregates are sufficient to render this paper offline.

## References

- [Breeden, D. T., and Litzenberger, R. H. (1978). Prices of state-contingent claims implicit in option prices. Journal of Business, 51(4), 621–651.](https://doi.org/10.1086/296025)
- [Gatheral, J., and Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces. Quantitative Finance, 14(1), 59–71.](https://arxiv.org/abs/1204.0646)
- [Han, J., Jentzen, A., and E, W. (2018). Solving high-dimensional partial differential equations using deep learning. PNAS, 115(34), 8505–8510.](https://www.pnas.org/doi/10.1073/pnas.1718942115)
- [Handal, R., and Hirano, M. (2026). KANHedge: Efficient hedging of high-dimensional options using Kolmogorov–Arnold network-based BSDE solver. arXiv:2601.11097.](https://arxiv.org/abs/2601.11097)
- [Liu, Z., et al. (2024). KAN: Kolmogorov–Arnold Networks. arXiv:2404.19756.](https://arxiv.org/abs/2404.19756)
- [Zhou, B. (2025). A Deep Learning Approach for Solving High-Dimensional Pricing and Risk Decision Models. SSRN working paper.](https://ssrn.com/abstract=5846680)
- [Kalshi historical data](https://docs.kalshi.com/getting_started/historical_data) · [Deribit historical trades](https://docs.deribit.com/api-reference/market-data/public-get_last_trades_by_currency_and_time) · [Polymarket Data API](https://docs.polymarket.com/migrate/data-api-v1-to-v2)
