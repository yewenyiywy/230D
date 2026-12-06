# Deep BSDE pricing with MLP and KAN networks

**Benchmarks, hedge ratios and an application to prediction-market digitals**

MFE 230D research project · Lex Qiu, Wenyi Ye, Aditya Aryan · December 2026

## Summary

> We put two networks of the same size, an MLP and a KAN, inside a Deep BSDE solver and compared them with Black–Scholes and Monte Carlo on calls and digitals written on 1, 10 and 100 assets. Both price within 0.4% of the reference, so the price cannot tell them apart. The hedge ratio can. With time-varying volatility in 100 dimensions the delta is about 20% too high while the price is right, and only the KAN corrects it with more training. Monte Carlo is still far faster than either network for these payoffs.

<!-- stats -->
- **0.4%** Largest price error of either network, from 1 to 100 assets, against exact or Monte Carlo references.
- **2% against 19%** Delta error of the 100-asset call after 2,000 training steps: the KAN, then the MLP.
- **11 of 12** Comparisons in which the KAN leaves less hedging error than the MLP. The twelfth is a tie.
- **1.9–3.5×** Training time of the KAN over the MLP at the same number of steps.

### What we found

1. *The price does not separate the networks.* Every price error is below 0.4%, and none grows with dimension (Section 3.1).
2. *A right price can come with a wrong delta.* In the 100-asset cases both networks overstate delta by about 20% after 400 steps, in every seed (Section 3.2).
3. *The KAN learns the hedge in fewer steps.* After 2,000 steps its delta error is 2–5%. The MLP's is still near 20% (Section 3.2).
4. *The KAN hedges better and costs more.* It leaves less hedging error in eleven of twelve comparisons and takes 1.9–3.5 times as long to train (Sections 3.3 and 3.4).
5. *Monte Carlo is faster for these payoffs.* It prices the 100-asset digital in 1.3 seconds; the solver needs 106 (Section 3.4).
6. *Time-varying volatility causes the delta error.* Ten assets with the same volatility path show the same error, and ten assets with constant volatility do not (Section 3.5).
7. *On Kalshi contracts the smile matters and the network does not.* A smile-consistent digital is within 0.70¢ of S&P 500 threshold midpoints; flat volatility is 2.95¢ away (Section 4).
8. *We see no model-free arbitrage.* Every two-sided Kalshi quote overlaps the band set by listed call spreads (Section 4).
9. *Options do not price dependence.* The same BTC–ETH digital is worth 8¢ or 23¢ depending on the correlation we assume (Section 5).

### Next steps

- Compare the two networks at equal training time, and across more than one KAN configuration.
- Test a nonlinear problem, such as different borrowing and lending rates, where Monte Carlo has no simple answer.
- Apply the KAN to the Kalshi panels, and collect executable quotes on both legs (Section 6).

## 1. The question and how we judge an answer

> Closed forms and Monte Carlo price most standard derivatives well. Neural solvers have been proposed for the cases they handle badly: payoffs on many correlated assets. We ask how a Deep BSDE solver, with an MLP or a KAN inside it, compares with the traditional methods on price, cost, scaling and the hedge ratio it implies.

### Two stages

Section 3 is a controlled benchmark. The model is known and exact references exist, so any error is numerical, and the two networks can be compared like for like. Sections 4 and 5 take the same pricing tools to prediction-market contracts, which are cash-or-nothing digitals. There the errors come from somewhere else: the settlement rule differs from the option's, and single-asset options say nothing about how assets move together.

### What is new here

The solver is that of [Han, Jentzen and E (2018)](https://www.pnas.org/doi/10.1073/pnas.1718942115), and the benchmark settings are those of [Zhou (2025)](https://ssrn.com/abstract=5846680). KANs were introduced by [Liu et al. (2024)](https://arxiv.org/abs/2404.19756), and [Handal and Hirano (2026)](https://arxiv.org/abs/2601.11097) compared a KAN with an MLP inside a BSDE hedger for basket options. We add digitals, time-varying volatility, a check of the delta against a reference, and quoted contracts.

### The scorecard

Every fit in Section 3 is judged on the same measures, listed in Table 1.

Table 1. The scorecard: what we report for every fit, and why.

| Measure | Definition and purpose |
| --- | --- |
| Price error | Absolute gap between the learned price and the reference, as a percentage of the reference, averaged over ten seeds. |
| Delta error | The same gap for delta at time 0. A solver can price well and hedge badly, so we check both. |
| Hedging error | Standard deviation of the hedged payoff over that of the unhedged payoff, on 4,096 paths not used in training. It judges the hedge along whole paths. Lower is better. |
| Training time | Seconds for one fit on the same GPU. |
| Paired test | Wilcoxon signed-rank test across the ten seeds. With the same seed both networks train on the same simulated paths, so the test compares the networks and not the paths. |

## 2. Method

> The solver learns the price as a single number and the hedge as a network. We change only the network: an MLP in one run, a KAN of the same size in the next. Everything else is held fixed.

### 2.1 The solver

The discounted price of a European payoff is a martingale. The discounted payoff therefore equals the initial price plus a stochastic integral against the Brownian motions that drive the assets. The solver treats the initial price as a trainable number and the integrand, which we call the *control*, as a network of time and the current prices. It simulates paths, adds up the integral over 40 or 50 time steps, and minimises the mean squared gap to the discounted payoff. The fitted control is the hedge: at each step it equals delta times price times volatility. One network is shared across assets. It returns one control for the shock common to all assets and one for each asset's own shock.

### 2.2 Two networks of equal size

The MLP has two hidden layers of width 32 with SiLU activations, 1,251 parameters in all. The KAN has two layers of width 10. Each of its connections carries its own learnable function of one variable, a cubic B-spline on five intervals plus a SiLU term, for 1,213 parameters. The loss, the Adam optimiser with cosine decay, the batch size of 128 and the ten seeds are the same for both. We train each for 400 steps and again for 2,000.

### 2.3 Cases and references

The payoffs are calls and $1 digitals on the arithmetic average of 1, 10 and 100 assets. Strike and starting prices are 100, expiry is one year and the rate is 5%. Volatility is 20% in the one- and ten-asset cases, with correlation 0.3 across the ten assets. The 100-asset case has correlation 0.2 and a volatility that moves through the year, 0.20 + 0.05 sin(2πt). Prices are checked against Black–Scholes in one dimension and Monte Carlo otherwise.

*Delta* here is the sum of the per-asset deltas at time 0: the change in price when every starting price rises by $1. The solver does not output it, so we read it from the controls at the first step. In one dimension the reference delta is exact. For baskets we condition on each asset's own shocks. The basket is then lognormal in the common shock, and the delta inside the expectation has a closed form. For the 100-asset call this gives 0.7211, against 0.7213 from bumping the prices and repricing.

## 3. Benchmark results

> Both networks price every case within 0.4%. In the 100-asset cases both get the delta wrong by about 20% after short training, and only the KAN fixes it with longer training. The KAN also leaves less hedging error, at two to three and a half times the training time. Neither is as fast as Monte Carlo.

### 3.1 The price does not separate the networks

Table 2. Every price error is below 0.4%. Mean absolute error across ten seeds, as a percentage of the reference.

| Payoff, assets | Reference | MLP, 400 steps | KAN, 400 steps | MLP, 2,000 steps | KAN, 2,000 steps |
| --- | --- | --- | --- | --- | --- |
| Call, 1 | 10.4506 | 0.11% | 0.12% | 0.13% | 0.11% |
| Call, 10 | 7.5723 | 0.14% | 0.12% | 0.12% | 0.08% |
| Call, 100 | 6.5559 | 0.11% | 0.11% | 0.17% | 0.12% |
| Digital, 1 | 0.5323 | 0.24% | 0.19% | 0.15% | 0.11% |
| Digital, 10 | 0.6057 | 0.29% | 0.26% | 0.22% | 0.23% |
| Digital, 100 | 0.6555 | 0.35% | 0.34% | 0.18% | 0.20% |

The errors do not grow with dimension. The paired test finds no difference between the networks in ten of the twelve cells (p > 0.05). In the other two the KAN is ahead by 0.03–0.04 percentage points. With the same seed both networks see the same simulated paths, and the noise in those paths is most of the price error.

### 3.2 A right price can come with a wrong delta

Table 3. In the 100-asset cases the delta is off by about 20% until the KAN is trained longer. Mean absolute delta error at time 0 across ten seeds, as a percentage of the reference delta.

| Payoff, assets | Reference delta | MLP, 400 steps | KAN, 400 steps | MLP, 2,000 steps | KAN, 2,000 steps |
| --- | --- | --- | --- | --- | --- |
| Call, 1 | 0.6368 | 0.7% | 0.5% | 0.5% | 0.8% |
| Call, 10 | 0.6814 | 0.9% | 0.7% | 0.7% | 0.7% |
| Call, 100 | 0.7211 | 22.6% | 19.1% | 19.4% | 2.2% |
| Digital, 1 | 0.0188 | 2.7% | 6.0% | 6.2% | 4.4% |
| Digital, 10 | 0.0293 | 1.9% | 3.3% | 6.1% | 1.9% |
| Digital, 100 | 0.0363 | 19.5% | 18.8% | 23.1% | 5.0% |

In the 100-asset cases the price is right and the delta is not. After 400 steps both networks overstate it by about 20%, in every seed. Training five times longer leaves the MLP where it was, 19% too high for the call and 23% for the digital. It brings the KAN to within 2–5%, in all ten seeds and for both payoffs (p = 0.002).

In one and ten dimensions the call deltas of both networks are within 1%. Digital deltas are noisier, and at 400 steps the MLP is the closer of the two in the one- and ten-asset cases.

### 3.3 The KAN leaves less hedging error

Delta error looks at one moment. Hedging error follows the control along whole paths. On that measure the KAN is lower than the MLP in eleven of twelve comparisons, each time significantly (p < 0.05). The twelfth, the ten-asset digital at 2,000 steps, is a tie at 0.45. At 2,000 steps the KAN's hedging error is 25% lower for the ten-asset call and 34% lower for the 100-asset call.

Figure 1. The KAN's hedge leaves less risk than the MLP's in eleven of twelve comparisons.

![Delta error and hedging error by case, network and training length](figures/kan_delta.png)

Note. Left: delta error from Table 3. Right: hedging error, the standard deviation of the hedged payoff over that of the unhedged payoff on 4,096 held-out paths. Ten seeds, Colab GPU. Sources: `empirical_results/kan_delta_gpu_400steps.json`, `kan_delta_gpu_2000steps.json`.

Digitals are hard for both networks. Hedging removes 81–91% of a call's standard deviation and 41–63% of a digital's, because the digital payoff jumps at the strike.

### 3.4 Monte Carlo is faster for these payoffs

Training time grows with dimension. On a GPU a 2,000-step fit takes the MLP 5 to 29 seconds and the KAN 10 to 98. At equal steps the KAN is 1.9–3.5 times slower. We did not run the comparison at equal time. In a check with one seed, the MLP's ten-asset delta under time-varying volatility did converge, after 8,000 steps.

Direct simulation beats both. On one CPU the 100-asset digital took 106 seconds to fit and 1.3 seconds to price by Monte Carlo with 500,000 antithetic pairs. A European payoff under known dynamics is a plain expectation, and that is the case Monte Carlo handles best. What the solver adds is a hedge along every path. Its natural use is a nonlinear problem, where the price is no longer an expectation.

### 3.5 Why the delta can be wrong when the price is right

The control is a function we can plot, so we asked three questions of it. Figure 2 shows the answers for one seed.

Figure 2. Both networks learn the shape of delta. After short training the delta is too high when volatility is low and too low when it is high.

![Learned delta against spot, KAN edge functions, and delta through time](figures/kan_interpret.png)

Note. Top: one-asset delta against the spot price at two dates, with the exact Black–Scholes delta, and the KAN's first-layer functions of the price. Bottom: at-the-money delta through time for a ten-asset call with the 100-asset case's volatility path, after 400 and 8,000 steps. One seed. Source: `empirical_results/kan_interpret.json`.

*Does the learned delta have the right shape?* In one dimension, yes for the call. The digital's delta is a bump at the strike that narrows towards expiry. At t = 0.9 the exact peak is 0.063. The KAN reaches 0.056 and the MLP 0.044. Over spot prices from 85 to 120 the KAN's error is about a third of the MLP's. Far from the strike, where few training paths go, the KAN is the rougher of the two.

*Where in time does the error sit?* We gave a ten-asset call the volatility path of the 100-asset case. After 400 steps the learned delta is too high where volatility is low and too low where it is high, for both networks. The control has not yet learned how volatility moves through the year, and the delta at time 0 inherits that error. The price escapes because it depends on the total variance over the year and not on when the variance arrives. Table 3 points the same way: ten assets with constant volatility have call deltas within 1%. The cause is the volatility path, not the number of assets.

*What does a KAN connection show?* Each connection is a function of one variable and can be drawn. The first-layer functions of the price are smooth and close to straight lines, so the curvature of delta is built in the second layer. The plots show where the network spends its capacity. They do not give a formula for the hedge.

## 4. Kalshi digitals priced from listed options

> A Kalshi threshold contract is a digital option, so listed options should price it. They do for the S&P 500 once the volatility smile is used: the smile-consistent price is within 0.70¢ of Kalshi's midpoint. The network adds nothing beyond the flat-volatility model it approximates, and we find no model-free arbitrage.

### Three prices and a band

A Kalshi threshold contract pays $1 if its reference ends above a level. When the reference, the time and the settlement rule match an option's, it is a cash-or-nothing call, and its value is the slope of the call price in the strike, −∂C/∂K ([Breeden and Litzenberger, 1978](https://doi.org/10.1086/296025)). We price it three ways: Black–76 with flat volatility; the Deep BSDE digital curve, an MLP solver trained on the normalised problem and within 0.43¢ of the exact curve; and a smile-consistent digital from a fitted SVI smile ([Gatheral and Jacquier, 2014](https://arxiv.org/abs/1204.0646)). A range contract is the difference of two thresholds. Call spreads at listed strikes, bought at the ask and sold at the bid, give a band that needs no model.

### Data

For BTC we use Deribit option snapshots taken just before 07:30 UTC for the 08:00 UTC expiry. Kalshi settles on a 60-second mean of BRTI, and Deribit on a 30-minute average of its own index ([Kalshi crypto settlements](https://help.kalshi.com/en/articles/13823838-crypto-markets)). For the S&P 500 we match PM-settled SPXW chains from a public [SPX archive](https://github.com/navnoorthapar/vol-system-dashboard/tree/52cffed502939ec22099d2f9eb00a226773ccd72/data_store/options/cboe) to Kalshi contracts on the same close, with the forward from put–call parity ([Cboe contract terms](https://www.cboe.com/tradable-products/sp-500/spx-options/spx-specifications/)). Kalshi quotes are never used in calibration. The sample is 154 BTC thresholds and 224 S&P 500 contracts. The BTC holdout starts on September 1, 2026 and the SPX holdout on November 9.

### The smile matters; the network does not

Table 4. The smile cuts the error on S&P 500 thresholds from about 3¢ to 0.70¢. Holdout mean absolute error against Kalshi midpoints, in cents per $1.

| Contract group | Quotes / dates | Black–76 | Deep BSDE | SVI |
| --- | --- | --- | --- | --- |
| Kalshi BTC thresholds | 27 / 3 | 2.39¢ | 2.20¢ | 2.35¢ |
| Kalshi SPX thresholds | 66 / 6 | 2.95¢ | 2.76¢ | 0.70¢ |
| Kalshi SPX ranges | 26 / 6 | 1.60¢ | 1.63¢ | 2.63¢ |

Figure 3. The Deep BSDE curve gives the same errors as flat-volatility Black–76, which is the model it was trained on.

![Holdout midpoint errors by model and prediction-market contract group](figures/market_quote_errors.png)

Note. Holdout mean absolute error against Kalshi midpoints by contract group and model, from Table 4.

The solver reproduces Black–76, as it should, so the gain on S&P 500 thresholds comes from the smile. The smile does not help on ranges or on BTC. Fit to quotes is also not forecast accuracy. On SPX thresholds the Brier scores are 0.354 for SVI, 0.323 for Black–76 and 0.352 for Kalshi's own midpoints, over six dates.

### No model-free arbitrage, and settlement matters

All 224 SPX outcomes agree with the official close. The median call-spread band is 9¢ wide on SPX and 100¢ on BTC, where listed strikes are too far apart to bound a threshold. Across 176 SPX and 85 BTC two-sided quotes, every Kalshi bid/ask overlaps its band. The settlement rule is a real difference: valuing the BTC contracts on Deribit's reference would flip five of the 154 payouts.

## 5. What options do not reveal: dependence

> A digital on several assets needs their joint distribution, and single-asset options give only the marginals. The correlation we assume can move the price almost threefold.

We took lognormal marginals implied by options and joined them with a Gaussian copula. A hypothetical $1 BTC–ETH digital that pays if the average return is above +0.20% is worth 8.26¢ at a correlation of −0.50 and 23.41¢ at +0.90. At a threshold of zero the same digital moves only from 47.82¢ to 48.78¢. A digital that needs both assets to rise ranges from 15.53¢ to 41.66¢.

Figure 4. How much the assumed correlation matters depends on the threshold.

![BTC–ETH digital value against assumed correlation for three thresholds](figures/basket_dependence.png)

Note. Value of a $1 BTC–ETH digital against the assumed correlation, for three thresholds. The marginals stay fixed.

We also priced seven settled Polymarket weekly rankings of eight coins by simulating joint returns. In the four holdout weeks the model and a rule that picks the current leader both chose 0 of 4 winners five days out and 4 of 4 six hours out. The model added nothing we could measure. Thin trading left six usable price comparisons.

## 6. Limits and next steps

> On price, both networks match the traditional methods up to 100 dimensions. On cost, neither matches Monte Carlo for a terminal payoff. Error does not grow with dimension, but training time does. The hedge ratio decides the comparison, and there the KAN is ahead at a higher training cost.

### What limits the conclusions

- *Equal steps, not equal time.* The KAN had the same number of steps as the MLP and two to three and a half times the seconds. With 8,000 steps the MLP's delta also converged in our one check.
- *One KAN configuration.* Width 10 and five spline intervals. We did not tune either network.
- *Delta at time 0 only.* Later deltas are judged only through the hedging error.
- *One seed for the plots.* Section 3.5 describes one fit of each network.
- *Linear problems.* A European payoff under known dynamics favours Monte Carlo. The benchmark does not test the solver where it has no simple competitor.
- *Small market holdouts.* Three to six dates. Option timestamps do not prove that both legs could be traded together, so the arbitrage check is on quotes and not on fills.
- *The KAN has not been applied to the Kalshi panels.* Section 4 uses the MLP solver.

### Next steps

In order of what we think they are worth:

1. *Compare at equal time.* Give the MLP the KAN's seconds and see whether the gap in delta and hedging error remains.
2. *A nonlinear case.* Different borrowing and lending rates make the price a nonlinear problem. That is the test of whether the solver earns its training time.
3. *Deltas along the path.* Check delta against the reference at several dates.
4. *The KAN on market data.* Run the KAN solver on the Kalshi panels and add executable quotes for both legs.

## Reproducibility and data availability

The repository holds the solver, both networks, the benchmark runs (ten seeds, 400 and 2,000 steps, on a Colab GPU), the market collectors, result summaries, figures and tests. Raw market records are collected locally. The saved aggregates are enough to render this paper offline.

## References

- [Breeden, D. T., and Litzenberger, R. H. (1978). Prices of state-contingent claims implicit in option prices. Journal of Business, 51(4), 621–651.](https://doi.org/10.1086/296025)
- [Gatheral, J., and Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces. Quantitative Finance, 14(1), 59–71.](https://arxiv.org/abs/1204.0646)
- [Han, J., Jentzen, A., and E, W. (2018). Solving high-dimensional partial differential equations using deep learning. PNAS, 115(34), 8505–8510.](https://www.pnas.org/doi/10.1073/pnas.1718942115)
- [Handal, R., and Hirano, M. (2026). KANHedge: Efficient hedging of high-dimensional options using Kolmogorov–Arnold network-based BSDE solver. arXiv:2601.11097.](https://arxiv.org/abs/2601.11097)
- [Liu, Z., et al. (2024). KAN: Kolmogorov–Arnold Networks. arXiv:2404.19756.](https://arxiv.org/abs/2404.19756)
- [Zhou, B. (2025). A Deep Learning Approach for Solving High-Dimensional Pricing and Risk Decision Models. SSRN working paper.](https://ssrn.com/abstract=5846680)
- [Kalshi historical data](https://docs.kalshi.com/getting_started/historical_data) · [Deribit historical trades](https://docs.deribit.com/api-reference/market-data/public-get_last_trades_by_currency_and_time) · [Polymarket Data API](https://docs.polymarket.com/migrate/data-api-v1-to-v2)
