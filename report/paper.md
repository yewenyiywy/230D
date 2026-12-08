# Deep BSDE for High-Dimensional Option Pricing and Hedging

**MLP and KAN networks against traditional methods, with an application to prediction markets**

MFE 230D research project · Lex Qiu, Wenyi Ye, Aditya Aryan · December 2026

## Abstract

We compare deep backward stochastic differential equation (Deep BSDE) solvers built on a multilayer perceptron (MLP) and on a Kolmogorov–Arnold network (KAN) with Monte Carlo, nested Monte Carlo and moment matching. We measure price accuracy, delta accuracy, hedging error and cost as the number of assets grows. For today’s price of a European basket option, Monte Carlo is the better tool. Both networks price calls and digitals on up to 100 assets within 0.4% of the reference, but Monte Carlo is faster, and a right price can come with a delta that is 20% wrong. The solver pays off when values and hedges are needed at many future states. At 10,000 future nodes of a 50-asset basket, the trained MLP returns values and deltas about 140 times more cheaply than nested Monte Carlo with a comparable hedging error. For an arithmetic basket without a closed form, both solvers hedge as well as nested Monte Carlo with 10,000 inner paths and price the option about 50 times more accurately than lognormal moment matching. We then use the solver where prediction markets need it. Kalshi threshold contracts are one-asset digitals, and a listed option smile prices them better than any network. Polymarket’s weekly “best-performing coin” contract is an eight-asset digital on the winner of a ranking, with no closed form and an indicator payoff that defeats pathwise Monte Carlo deltas. Trained once per week, the solver returns all eight prices and their 64 hedge ratios at any hour in about two microseconds. On 500 simulated weeks its hedge leaves 9% more risk than the reference delta, against 17% for plain Monte Carlo with 1,000 draws. On eight realised weeks it forecasts the winner as well as the reference and cuts the hedged P&L of a short contract from 31¢ to 11¢ per $1. Training happens once, offline, before the week opens. During trading a hedge request for one state takes 0.08 milliseconds, against 0.7 milliseconds for plain Monte Carlo with 10,000 draws, which hedges slightly better, and 7 milliseconds for the reference. That gap widens with the rebalancing frequency. Away from time 0 the KAN matched or trailed the MLP at about ten times the training cost.

**Keywords** · Deep BSDE, Kolmogorov–Arnold networks, delta hedging, nested Monte Carlo, basket options, digital options, prediction markets

## 1. Introduction

Closed forms and Monte Carlo price most standard derivatives well. They struggle in two places. A payoff on many correlated assets usually has no closed form, and grid methods cannot handle a hundred dimensions. Monte Carlo still gives the price, but only one number for one state: it does not give the hedge along the way, and a value at a future state needs a fresh simulation.

The Deep BSDE solver of [Han, Jentzen and E (2018)](https://www.pnas.org/doi/10.1073/pnas.1718942115) is one answer. It writes the price as a backward stochastic differential equation and trains a neural network to be the hedge, so the price and the hedging strategy come out together. The network is usually an MLP. [Liu et al. (2024)](https://arxiv.org/abs/2404.19756) proposed the KAN, which puts a learnable curve on every connection, and [Handal and Hirano (2026)](https://arxiv.org/abs/2601.11097) used one inside a BSDE hedger for basket options.

Our question is how a Deep BSDE solver with an MLP or a KAN compares with traditional methods on four things: the accuracy of the price, the accuracy of the hedge, the cost, and how these change with the number of assets. We answer it in three steps.

1. *A controlled benchmark at time 0* (Section 3) follows the settings of [Zhou (2025)](https://ssrn.com/abstract=5846680). Exact references exist, so every error is numerical and the two networks can be compared on equal terms.
2. *Values and hedges away from time 0* (Section 4). Exposure profiles, hedge simulations and repeated rebalancing need the value and delta at many future states. There Monte Carlo must nest a simulation inside every state, while a trained solver needs one forward pass.
3. *Prediction markets* (Section 5). Their contracts are digital options. A single-asset threshold contract is a check on option-implied pricing. A weekly ranking of eight coins is a high-dimensional digital without a closed form, and it is the case the solver was built for.

## 2. Method

### 2.1 A price is a BSDE

Let *V*(t, S) be the price of a European claim with payoff *g* at expiry *T* on *d* assets that follow geometric Brownian motion under the pricing measure. The discounted price is a martingale, and a Brownian martingale is a stochastic integral. At expiry this reads

$$ e^{-rT} g(S_T) = V_0 + \int_0^T \sum_{i=1}^{d} \Delta_t^i \, d\left(e^{-rt} S_t^i\right), \qquad \Delta_t^i = \dfrac{\partial V}{\partial S^i}(t, S_t) \tag{1} $$

Equation (1) is a hedging statement. Start with *V*₀, hold Δᵢ shares of each asset, and the account ends at the payoff on every path. A Deep BSDE solver searches for a number *V*₀ and a function Δ that make (1) hold on simulated paths. It is never shown a price or a delta. The only training signal is the simulated payoff.

### 2.2 Two solvers

*Terminal-loss solver* (Section 3). The price today is a trainable number *y*₀, and a network gives the integrands of (1) at each of *N* time steps. With the integral replaced by the sum *I* of hedge gains along each path, training minimises the squared terminal error:

$$ L(y_0, \theta) = \mathbb{E}\left[\left(y_0 + I - e^{-rT} g(S_T)\right)^2\right] \tag{2} $$

One network is shared by all assets. For asset *i* at step *k* it sees the asset’s log price, the average log price and the time, and its features feed controls on the asset’s own and the common shock. This solver returns a price only at time 0.

*Value-and-hedge solver* (Sections 4 and 5). We want a value and a hedge at every time and state, so both are networks: *u*(t, x) for the value and Δ(t, x) for the hedge, where x is the vector of log returns. On a path with rebalancing dates tₖ, the discounted hedge gain over step *k* is

$$ G_k = \sum_{i=1}^{d} \Delta^i(t_k, x_k)\left(e^{-rt_{k+1}} S^i_{t_{k+1}} - e^{-rt_k} S^i_{t_k}\right) \tag{3} $$

and the loss has a global and a local part:

$$ L = \mathbb{E}\left[\left(u(t_0, x_0) + \sum_{k=0}^{N-1} G_k - e^{-rT} g\right)^2\right] + \mathbb{E}\left[\sum_{k=0}^{N-1}\left(e^{-rt_{k+1}} u_{k+1} - e^{-rt_k} u_k - G_k\right)^2\right] \tag{4} $$

with the payoff in place of *u* at expiry. The global term is the terminal error of the discrete self-financing hedge, as in Han, Jentzen and E. It trains Δ to hedge on the rebalancing grid itself. The local term is the one-step martingale property of the value, as in [Raissi (2018)](https://arxiv.org/abs/1804.07010) and [Huré, Pham and Warin (2020)](https://doi.org/10.1090/mcom/3514). It pins down *u* at every intermediate state. Algorithm 1 gives the procedure.

Algorithm 1. Training the value-and-hedge solver.

```
Input    payoff g, dates t_0 … t_N, networks u and Δ (MLP or KAN), batch M, steps J
for j = 1 … J:
    simulate M paths x_0 … x_N of the model, with x_0 = 0
    for every path and date k:
        u_k ← u(t_k, x_k);   Δ_k ← Δ(t_k, x_k)
        G_k ← Σ_i Δ_k[i] · (discounted S_i at k+1 − discounted S_i at k)
    u_N ← g(x_N)
    global ← mean over paths of (u_0 + Σ_k G_k − discounted g)²
    local  ← mean over paths of Σ_k (discounted u_{k+1} − discounted u_k − G_k)²
    update u and Δ with one Adam step on global + local (one-cycle learning rate)
Return   u and Δ, which can be evaluated at any (t, x)
```

The hedge network uses the payoff’s form but no pricing formula. A basket payoff depends on the assets only through the basket level *B*, so by the chain rule the hedge lies mostly along ∂B/∂Sᵢ. For baskets we set

$$ \Delta^i(t, x) = a(t, x)\,\dfrac{\partial B}{\partial S^i} + 0.3\,\dfrac{r_i(t, x)}{d} \tag{5} $$

where *a* is a learned basket delta and *r* a small learned per-asset correction. Both networks also see the basket’s standardised log-moneyness. Section 5.2 adapts the same idea to the ranking contract.

### 2.3 Two networks: MLP and KAN

The MLP mixes its inputs with weight matrices and applies one fixed curve, SiLU, to every unit. The KAN works the other way round. Every connection from input *p* to output *q* has its own learnable curve, and an output is the sum of the curves arriving at it:

$$ y_q = b_q + \sum_{p}\phi_{qp}(z_p), \qquad \phi_{qp}(z) = w_{qp}\,\mathrm{silu}(z) + \sum_{m} c_{qpm}\,B_m(z) \tag{6} $$

The *B*ₘ are cubic B-splines on a uniform grid. In Section 3 the networks are matched in size: an MLP with two hidden layers of width 32 (1,251 parameters) and a KAN with two layers of width 10 on five grid intervals (1,213). In Sections 4 and 5 the MLP has three hidden layers of width 64 and the KAN two layers of width 16 on eight intervals. Loss, optimiser, batches and seeds are the same for both networks.

### 2.4 Traditional baselines

*Monte Carlo* samples terminal states exactly with antithetic pairs and estimates the delta pathwise. *Nested Monte Carlo* values a future state by running *K* fresh inner paths from it. Drawing the terminal state in one exact step is the cheapest nested scheme. The stepped variant simulates every remaining date, as a path-dependent payoff or a model without an exact transition requires. *Moment matching* ([Levy, 1992](https://doi.org/10.1016/0261-5606%2892%2990013-N)) replaces the arithmetic basket by a lognormal with the same first two moments and differentiates the resulting Black formula. For indicator payoffs the pathwise delta is zero, so Section 5.2 uses the *likelihood-ratio* delta and, as the reference, *conditional Monte Carlo*, which integrates one Gaussian shock analytically.

All CPU timings in Sections 4 and 5 come from one 10-core laptop. The solvers trained five at a time with two threads each, while each Monte Carlo baseline ran with eight threads, so the timing comparison favours Monte Carlo.

## 3. Today’s Price: A Controlled Benchmark

We follow Zhou’s settings. Prices and strikes are 100, maturity is one year and the rate is 5%. The 10-asset basket has volatility 20% and equicorrelation 0.3. The 100-asset basket has correlation 0.2 and time-varying volatility σ(t) = 0.20 + 0.05 sin(2πt). Each case is run with the arithmetic-average call and a $1 digital on the same threshold. Black–Scholes gives the one-asset reference. Monte Carlo with 500,000 antithetic pairs gives the basket prices, and conditional Monte Carlo gives the basket deltas: given each asset’s own shocks, the basket is lognormal in the common shock. The terminal-loss solver uses 40 time steps for one asset and 50 otherwise, batches of 128 and ten seeds, trained for 400 and for 2,000 steps on a GPU.

Table 1. Prices do not separate the networks; deltas do. Mean absolute error across ten seeds as a percentage of the reference. Basket deltas are read from the control on the common shock.

| Payoff, assets | Price, MLP | Price, KAN | Delta, MLP, 400 steps | Delta, KAN, 400 steps | Delta, MLP, 2,000 steps | Delta, KAN, 2,000 steps |
| --- | --- | --- | --- | --- | --- | --- |
| Call, 1 | 0.13% | 0.11% | 0.7% | 0.5% | 0.5% | 0.8% |
| Call, 10 | 0.12% | 0.08% | 0.9% | 0.7% | 0.7% | 0.7% |
| Call, 100 | 0.17% | 0.12% | 22.6% | 19.1% | 19.4% | 2.2% |
| Digital, 1 | 0.15% | 0.11% | 2.7% | 6.0% | 6.2% | 4.4% |
| Digital, 10 | 0.22% | 0.23% | 1.9% | 3.3% | 6.1% | 1.9% |
| Digital, 100 | 0.18% | 0.20% | 19.5% | 18.8% | 23.1% | 5.0% |

Note. Price errors are after 2,000 steps; after 400 steps they are 0.11–0.35% for both networks. Sources: `empirical_results/kan_delta_gpu_400steps.json` and `kan_delta_gpu_2000steps.json`.

Every price is within 0.4% of its reference, and the error does not grow with the number of assets. A paired Wilcoxon test across seeds finds no difference between the networks in ten of twelve price cells. The delta is another matter. In the 100-asset cases both networks overstate it by about 20% after 400 steps, in every seed, while the price is right. Five times more training leaves the MLP 19–23% too high on average and brings the KAN’s mean error down to 2% for the call and 5% for the digital. Every KAN seed is closer than every MLP seed. The cause is the time-varying volatility, not the dimension. In a one-seed check, a ten-asset call given the same volatility path shows the same bias, and with constant volatility the ten-asset call deltas are within 1%. The price depends only on total variance over the year, so it converges long before the hedge learns when the variance arrives.

Figure 1. The KAN’s hedge leaves less risk than the MLP’s in eleven of twelve comparisons.

![Delta error and hedging error by case, network and training length](figures/kan_delta.png)

Note. Left: delta error from Table 1. Right: standard deviation of the hedged payoff divided by the unhedged one, on 4,096 held-out paths. Ten seeds, Colab GPU.

The KAN costs 1.9–3.5 times as long per step: on the GPU a 2,000-step fit takes the MLP 5–29 seconds and the KAN 10–98. Direct simulation beats both for a price. On one CPU the 100-asset digital took 106 seconds to fit and 1.3 seconds to price by Monte Carlo. A European price today is a plain expectation, which is the case Monte Carlo handles best.

## 4. Values and Hedges Away From Time 0

Once trained, a value-and-hedge solver returns a value and a hedge ratio at any time and state for the cost of one forward pass. Monte Carlo must run a fresh inner simulation at each such point. We test whether that trade pays off in two experiments on basket calls with up to 50 assets.

### 4.1 Market and settings

Assets follow correlated geometric Brownian motion with a 5% rate, a one-year maturity and 20 rebalancing dates. All options are at-the-money basket calls with spot and strike 100. The market is heterogeneous. Volatilities range from 10% to 60%, and one market factor has loadings from 0.2 to 0.9, so ρᵢⱼ = βᵢβⱼ. The arithmetic basket is visibly non-lognormal in this market, while the geometric basket call keeps an exact value and delta at every node. Each solver run uses 3,000 Adam steps with batches of 512 paths, and we report the mean of two seeds.

### 4.2 Experiment 1: values and deltas at future nodes

Risk calculations such as exposure profiles, hedge simulations and margin need the option’s value and delta along many simulated scenarios. We evaluate 500 scenario paths at all 20 dates, giving 10,000 nodes, for the heterogeneous geometric basket call. Its exact solution scores every method.

Table 2. Values and deltas at 10,000 future nodes for 50 assets. Value error is the root mean square error as a percentage of today’s exact value. Delta error is the relative root mean square error over all assets and nodes. The hedge column is the standard deviation of the hedged P&L when each method’s delta is used along the same 500 paths.

| Method | Value error | Delta error | Hedged P&L std | Seconds per node |
| --- | --- | --- | --- | --- |
| Exact delta | – | – | 1.367 | – |
| Nested MC, K = 100 | 8.21% | 4.77% | 1.442 | 3.4 × 10⁻⁵ |
| Nested MC, K = 1,000 | 2.58% | 1.51% | 1.391 | 3.4 × 10⁻⁴ |
| Nested MC, K = 1,000, stepped | 2.59% | 1.52% | 1.386 | 2.0 × 10⁻³ |
| Nested MC, K = 10,000 | 0.83% | 0.48% | 1.365 | 3.4 × 10⁻³ |
| Deep BSDE + MLP | 3.26% | 10.75% | 1.388 | 2.4 × 10⁻⁶ |
| Deep BSDE + KAN | 3.26% | 17.11% | 1.384 | 3.8 × 10⁻⁵ |
| MLP, unconstrained delta head | 3.70% | 24.85% | 1.496 | 1.8 × 10⁻⁶ |
| KAN, unconstrained delta head | 4.13% | 27.97% | 1.509 | 4.5 × 10⁻⁵ |

The solvers’ values and hedges are about as accurate as nested Monte Carlo with 1,000 inner paths, although their per-asset deltas are much less accurate. Most of the per-asset error offsets across assets and is diversified away in the hedge. For one MLP seed the basket-direction error is 4.6%, and weighting the error by its contribution to the hedge’s instantaneous variance gives 2.5%. The corresponding figures for nested Monte Carlo with 1,000 paths are 1.3% and 1.3%. The solver also learns the hedge on the 20-date grid itself, not the continuous-time delta. At 10 assets both solvers hedge slightly better than the exact continuous-time delta, with standard deviations of 1.589 and 1.588 against 1.592. The trained MLP costs 2.4 microseconds per node, about 140 times less than nested Monte Carlo at comparable hedge quality, after 163 seconds of training. The last two rows are an ablation with an unconstrained d-dimensional delta head. Without the basket-direction factorisation (5), the delta error at 50 assets rises to about 25% and the hedge deteriorates to 1.50.

Figure 2. Both solvers track the exact exposure profile; nested Monte Carlo at a similar per-node cost is noisier.

![95% potential future exposure profile from three methods against the exact profile](figures/bsde_dynamic_pfe.png)

Note. The 95% potential future exposure of a long position at each date across the 500 scenarios, 50 assets. Nested Monte Carlo with 100 inner paths has a similar per-node cost to the KAN.

### 4.3 Experiment 2: hedging an arithmetic basket without a closed form

The arithmetic basket call has no closed-form value or delta. We hedge a short position on 1,000 fresh paths with 20 rebalances and compare each method’s hedged P&L with nested Monte Carlo at 10,000 inner paths, the most accurate baseline.

Table 3. Delta hedging the heterogeneous arithmetic basket call with 50 assets. Price error is relative to a 2²² pair Monte Carlo reference. Excess standard deviation is relative to nested Monte Carlo with 10,000 inner paths, with a 95% paired-bootstrap interval.

| Method | Price error | Hedged P&L std | Excess std [95% CI] | Seconds per node |
| --- | --- | --- | --- | --- |
| Levy moment matching | 1.39% | 1.407 | −0.004 [−0.012, +0.004] | 4.9 × 10⁻⁶ |
| Nested MC, K = 100 | – | 1.472 | +0.060 [+0.028, +0.091] | 7.1 × 10⁻⁵ |
| Nested MC, K = 1,000 | – | 1.414 | +0.003 [−0.009, +0.014] | 6.9 × 10⁻⁴ |
| Nested MC, K = 10,000 | – | 1.412 | 0 | 6.9 × 10⁻³ |
| Deep BSDE + MLP | 0.02% | 1.427 | +0.015 [−0.007, +0.039] | 1.5 × 10⁻⁶ |
| Deep BSDE + KAN | 0.03% | 1.412 | +0.000 [−0.023, +0.024] | 3.2 × 10⁻⁵ |

Figure 3. Only nested Monte Carlo with 100 inner paths is distinguishable from the best hedge.

![Hedged P&L standard deviation against total computation time](figures/bsde_hedge.png)

Note. Each point is one method, 50 assets. The horizontal axis includes training time for the solvers.

Neither solver’s hedge is distinguishable from nested Monte Carlo with 10,000 inner paths, which costs 0.007 seconds per node. Levy’s approximation hedges equally well at negligible cost but misprices the option by 1.39%, about 50 times the solvers’ error. At 10 assets its price error is 1.87% and the MLP’s excess of 0.026 is marginally significant. Discrete rebalancing dominates the hedging error, so any reasonably accurate delta lands near the same floor. The two costs of the solver arise at different times. Training, about 150 seconds for the MLP, can be done before trading starts. During trading the MLP returns a delta in about 1.5 microseconds per node, about 450 times faster than nested Monte Carlo with 1,000 inner paths, which needs 14 seconds for the 20,000 nodes of this experiment.

## 5. Application: Prediction Markets

A prediction-market contract pays $1 if an event happens. When the event is a price crossing a level, the contract is a digital option. We first price one-asset Kalshi thresholds from listed options, which tests the inputs rather than the solver. We then turn to a contract the traditional tools handle badly: a weekly ranking of eight coins on Polymarket.

### 5.1 Kalshi thresholds are one-asset digitals

A Kalshi threshold contract pays $1 if its reference index ends above a level *K*. When the index, the time and the settlement rule match a listed option’s, its price is the slope of the call price in the strike, *D*(K) = −∂C/∂K ([Breeden and Litzenberger, 1978](https://doi.org/10.1086/296025)). We price it three ways: Black–76 with one flat volatility, *D* = Φ(d₂); a one-asset Deep BSDE network trained on the normalised flat-volatility digital, which is within 0.43¢ of Black–76; and the strike derivative of an SVI smile fitted to listed options of the same expiry ([Gatheral and Jacquier, 2014](https://arxiv.org/abs/1204.0646)). Call spreads between listed strikes, at bid and ask, bound the digital without a model.

For Bitcoin we use Deribit option snapshots just before 07:30 UTC for the 08:00 UTC expiry. Kalshi settles on a 60-second mean of the CF Benchmarks BRTI and Deribit on a 30-minute average of its own index ([Kalshi crypto settlements](https://help.kalshi.com/en/articles/13823838-crypto-markets)). For the S&P 500 we match PM-settled SPXW chains from a public [SPX archive](https://github.com/navnoorthapar/vol-system-dashboard/tree/52cffed502939ec22099d2f9eb00a226773ccd72/data_store/options/cboe) to Kalshi closing contracts, with the forward from put–call parity. Kalshi quotes are never used in calibration. The sample is 154 Bitcoin thresholds and 224 S&P 500 contracts, with holdouts from September 1 and November 9, 2026.

Table 4. The smile matters and the network does not. Holdout mean absolute error against Kalshi midpoints, in cents per $1.

| Contract group | Quotes / dates | Black–76 | Deep BSDE | SVI smile |
| --- | --- | --- | --- | --- |
| Kalshi BTC thresholds | 27 / 3 | 2.39¢ | 2.20¢ | 2.35¢ |
| Kalshi SPX thresholds | 66 / 6 | 2.95¢ | 2.76¢ | 0.70¢ |
| Kalshi SPX ranges | 26 / 6 | 1.60¢ | 1.63¢ | 2.63¢ |

The network reproduces Black–76, as it should, so the gain on S&P 500 thresholds comes from the smile. A one-asset digital under a known volatility has a closed form, and a solver adds nothing to it. All 224 S&P 500 outcomes reconcile with the official close. The median call-spread band is 9¢ on the S&P 500 and 100¢ on Bitcoin, where listed strikes are too far apart, and every two-sided Kalshi quote overlaps its band, so we find no model-free arbitrage. The settlement rule is a real difference: valuing the Bitcoin contracts on Deribit’s reference would flip five of the 154 payouts.

Options on single assets say nothing about how assets move together. A hypothetical $1 digital on the average BTC and ETH return above +0.20% is worth 8.26¢ at correlation −0.5 and 23.41¢ at +0.9, with the option-implied marginals fixed. Multi-asset contracts need a joint model, and that is where a high-dimensional solver belongs.

### 5.2 Weekly coin rankings: a Deep BSDE quoting and hedging engine

Each week Polymarket lists eight $1 contracts, one per coin: BTC, ETH, SOL, XRP, DOGE, BNB, HYPE and ZEC. The coin with the highest return from Monday 00:00 UTC to the next Monday pays $1, measured on Binance spot (the HYPE perpetual for HYPE). A market maker quoting the event needs eight prices that sum to one at every hour, and how much of each coin to hold against each contract. The contract is a digital option on the argmax of eight correlated returns. It has no closed form. Its payoff is an indicator, so the pathwise Monte Carlo delta is zero on every path, and Monte Carlo must fall back on likelihood-ratio or finite-difference deltas ([Glasserman, 2003](https://doi.org/10.1007/978-0-387-21617-1)). Every new hour needs a fresh simulation.

*Model.* The state is each coin’s log return since the week opened. Coins follow correlated geometric Brownian motion with zero drift in price, so each contract’s price is a probability and a martingale. Each week is calibrated only to the 26 days of hourly Binance returns before it opens: historical volatilities, which range from 33% to 133% a year, and the sample correlation shrunk 25% towards the identity. Under this model a conditional Monte Carlo estimator integrates the winner’s own Gaussian shock analytically. With 20,000 draws per node it is our reference.

*Solver.* We reuse the value-and-hedge solver of Section 2.2 with hourly rebalancing, 168 dates a week. The value network outputs eight logits *f* and the prices are their softmax, so they are positive and sum to one by construction. The hedge network outputs an 8 × 8 matrix of dollar deltas *D*, the notional of coin *i* to hold per $1 of contract *j*:

$$ p_j(t, x) = \dfrac{e^{f_j(t, x)}}{\sum_k e^{f_k(t, x)}}, \qquad dp_j = \sum_{i=1}^{8} D_{ji}\,\dfrac{dS^i}{S^i}, \qquad \sum_{i} D_{ji} = 0 = \sum_{j} D_{ji} \tag{7} $$

The two identities follow from the contract. A move shared by all coins does not change the ranking, and the prices always sum to one. We impose them by double-centring the network’s output. We also scale it by the natural size of a digital’s delta, 1/(s√(T − t)), where *s* is a typical volatility of the gap between two coins. As in (5), the inputs use the payoff’s form but no pricing formula: the time, each coin’s return relative to the cross-sectional mean, and each coin’s gap to its best competitor, xᵢ minus the largest other xₖ, divided by s√(T − t). Each fit uses 3,000 Adam steps with batches of 256 simulated weeks. A variant takes the hedge as the gradient of the price network, D = ∂p/∂x, which satisfies (7) automatically.

*Experiment 3: a simulated week.* We simulate 500 weeks under the model calibrated to the week of November 30, the most recent and most volatile, and evaluate every method at all 84,000 hourly nodes against the reference. The hedge column sells each contract and holds the method’s deltas hourly; it reports the standard deviation of the P&L per $1 contract, averaged over the eight contracts.

Table 5. Pricing and hedging all eight ranking contracts at 84,000 hourly nodes. Price error is the root mean square error in cents per $1. Delta error is the relative root mean square error of the 8 × 8 dollar deltas. The interval is a paired bootstrap of the hedge’s P&L standard deviation relative to the reference delta’s.

| Method | Price error | Delta error | Hedged P&L std [vs reference, 95% CI] | Seconds per node |
| --- | --- | --- | --- | --- |
| No hedge | – | – | 32.3¢ | – |
| Conditional MC, 20,000 draws (reference) | – | – | 8.3¢ | 2.2 × 10⁻² |
| Conditional MC, 1,000 draws | 0.28¢ | 2.7% | 8.4¢ [1.00, 1.01] | 4.9 × 10⁻⁴ |
| Plain MC, likelihood ratio, 1,000 draws | 0.75¢ | 17.1% | 9.7¢ [1.12, 1.23] | 1.5 × 10⁻⁴ |
| Plain MC, likelihood ratio, 10,000 draws | 0.24¢ | 5.5% | 8.5¢ [1.01, 1.04] | 1.2 × 10⁻³ |
| Deep BSDE + MLP | 1.01¢ | 13.5% | 9.0¢ [1.04, 1.13] | 1.8 × 10⁻⁶ |
| Deep BSDE + MLP, D = ∂p/∂x | 0.82¢ | 14.3% | 9.4¢ [1.08, 1.18] | 1.1 × 10⁻⁵ |
| Deep BSDE + KAN | 1.53¢ | 22.9% | 10.3¢ [1.18, 1.31] | 1.9 × 10⁻⁵ |

Note. Solver rows average two seeds; their intervals are for seed 0. Training took 433 seconds for the MLP, 2,746 for the gradient variant and 5,433 for the KAN, five fits at a time with two threads each. Today’s prices from every solver are within 0.07¢ of the reference.

Hedging removes about three quarters of the P&L standard deviation of a short ranking contract. The rest comes from the jumps in a digital’s value as the leader changes between hourly rebalances. The MLP solver prices every node to within about a cent and leaves 9% more hedging risk than the reference delta. Plain Monte Carlo with 1,000 draws leaves 17% more at 80 times the MLP’s cost per node. With 10,000 draws plain Monte Carlo hedges better than the solver, at 660 times its cost per node. The gradient variant has a slightly better price, a slightly worse hedge and six times the training time. The KAN is worse on every measure and took almost thirteen times as long to train as the MLP.

*Experiment 4: eight realised weeks.* We train a solver for each settled week from October 12 to November 30, 2026, then run it along the week’s realised hourly Binance path. All eight winners on this path match Polymarket’s payouts. Polymarket’s own quotes cannot serve as a benchmark: the archived hourly midpoints of the eight contracts sum to between $2.7 and $4.0 instead of $1, most sit near 50¢, and the eight weeks recorded seven fills before the six-hour cutoff. We therefore score each method’s hourly prices against the realised winner and backtest its hedge on the realised path. Every contract is sold at the reference’s opening price, so the hedge is the only difference.

Table 6. Eight realised weeks, 64 contracts. Price gap is the root mean square gap to the reference on the realised states. The Brier score sums squared errors over the eight outcomes and averages over hours and weeks. The hedge column is the root mean square P&L per $1 contract, with a week-clustered bootstrap interval of its ratio to the reference delta’s.

| Method | Price gap | Brier, every hour | Brier, 5 days left | Brier, 6 hours left | Hedged P&L [vs reference, 95% CI] |
| --- | --- | --- | --- | --- | --- |
| Uniform, 1/8 each | – | 0.875 | 0.875 | 0.875 | – |
| Current leader wins | – | 0.717 | 1.250 | 0.000 | – |
| No hedge | – | – | – | – | 31.2¢ |
| Conditional MC (reference) | – | 0.469 | 0.654 | 0.062 | 9.8¢ |
| Plain MC, likelihood ratio, 10,000 draws | 0.25¢ | 0.469 | 0.653 | 0.062 | 9.3¢ [0.90, 1.00] |
| Deep BSDE + MLP | 0.92¢ | 0.471 | 0.655 | 0.066 | 10.6¢ [0.88, 1.20] |
| Deep BSDE + KAN | 1.63¢ | 0.480 | 0.664 | 0.075 | 12.4¢ [1.11, 1.37] |

Note. MLP rows average two seeds and KAN rows use one. Realised volatility exceeded the calibrated volatility in seven of the eight weeks.

On real paths the MLP solver stays within a cent of the reference and forecasts the winner as well as it does. Its hourly Brier score is 0.471 against the reference’s 0.469, and both far better than the uniform price or the current leader, except in the last hours, when the leader is almost always right. Its hedge cuts the root mean square P&L of a short contract from 31.2¢ to 10.6¢ per $1, although realised volatility exceeded the calibration in seven weeks. With eight weeks the hedge cannot be told apart from the reference delta’s. The KAN’s hedge is 26% worse than the reference’s.

Figure 4. The solver tracks the reference through a week the current leader got wrong.

![Hourly prices of two ranking contracts in the week of November 23 from the solver and the reference](figures/bsde_ranking_week.png)

Note. Week of November 23, 2026, along the realised Binance path. DOGE led for most of the week and HYPE overtook it in the final hour. Solid lines are the MLP solver, dotted lines the conditional Monte Carlo reference. Vertical lines mark five days and six hours before settlement.

Figure 5. Every hedge removes most of the risk; the MLP comes close to the reference and the KAN trails.

![Hedged P&L of a short ranking contract under each method’s delta, simulated and realised](figures/bsde_ranking_hedge.png)

Note. Left: standard deviation across 500 simulated weeks, averaged over the eight contracts (Table 5). Right: root mean square across 64 realised contracts (Table 6).

The solver turns an eight-asset digital into a quoting and hedging engine, and its two costs fall at different times. Training, 433 seconds for the MLP here, uses only data from before the week opens, so it is finished before the first quote. What matters during the week is the response time: how long a hedge request takes once the coins move.

Table 7. Response time for one state: all eight prices and their 64 hedge ratios, on one CPU thread, median of repeated calls (`empirical_results/bsde/ranking/latency.json`). The hedge column repeats Table 5.

| Method | Response time | Hedge risk vs reference |
| --- | --- | --- |
| Deep BSDE + MLP | 0.08 ms | +9% |
| Deep BSDE + KAN | 0.29 ms | +23% |
| Plain MC, likelihood ratio, 1,000 draws | 0.10 ms | +17% |
| Plain MC, likelihood ratio, 10,000 draws | 0.74 ms | +2% |
| Conditional MC, 1,000 draws | 0.67 ms | +1% |
| Conditional MC, 20,000 draws (reference) | 7.1 ms | 0 |

Plain Monte Carlo with 1,000 draws responds about as fast as the MLP but leaves twice its excess hedging risk. The Monte Carlo methods that hedge better take 8 to 85 times longer. For one state the network’s time is mostly framework overhead. In batches, for a book of positions or a set of risk scenarios, the MLP costs 1.8 microseconds per state, 80 to 660 times less than plain Monte Carlo (Table 5). Response time is paid on every rebalance, and training is paid once. Hourly hedging of one contract needs 168 hedge decisions a week, and minute-level hedging about 10,000. The faster the rebalancing and the larger the book, the larger the solver’s advantage. The solver also needs only a simulator. Under dynamics with no tractable density, the likelihood-ratio and conditional estimators are unavailable and Monte Carlo would have to difference an indicator. We did not test such dynamics.

## 6. Discussion and Conclusion

### 6.1 Findings

1. *For a price today, use Monte Carlo.* Both networks price calls and digitals on up to 100 assets within 0.4% of the reference, but Monte Carlo is one to two orders of magnitude faster (Section 3).
2. *A right price can come with a wrong delta.* Under time-varying volatility the 100-asset delta stays about 20% too high long after the price has converged. Longer training fixes it for the KAN and not for the MLP (Section 3).
3. *The solver pays off when values and hedges are needed at many states.* At 10,000 future nodes the trained MLP matches nested Monte Carlo with 1,000 inner paths on value and hedge at about 1/140 of the cost per node (Section 4.2).
4. *Hedge quality hides delta error.* Per-asset delta errors of 10–23% still give hedges close to the best available, because errors offset across assets and discrete rebalancing dominates. Building the payoff’s structure into the hedge network, the basket gradient in (5) and the ranking identities in (7), was needed to reach that level (Sections 4.2 and 5.2).
5. *Without a closed form the solver prices more accurately than approximations.* For the arithmetic basket it is about 50 times more accurate than moment matching and hedges as well as nested Monte Carlo with 10,000 inner paths (Section 4.3).
6. *On prediction markets the solver is useful where the contract has several assets.* For one-asset Kalshi thresholds the option smile matters and the network adds nothing (Section 5.1). For the eight-coin ranking it returns coherent prices and hedges at any hour. On real weeks it forecasts the winner as well as the reference and cuts hedged risk by two thirds (Section 5.2).
7. *Training time and response time are different costs.* Training is done once and offline, before the hedge is needed. What a hedger waits for during trading is the response time, where the trained network is 8 to 85 times faster than Monte Carlo of better hedge quality for a single state, and 80 to 660 times faster per state in batches (Section 5.2).
8. *The KAN did not beat the MLP away from time 0.* Its time-0 delta was better under time-varying volatility. At future nodes, in hedging and on the ranking contract it matched or trailed the MLP at about ten times the training cost (Sections 3–5).

### 6.2 Limitations

- *Known, Gaussian dynamics.* Every experiment uses geometric Brownian motion, where Monte Carlo can sample exactly and the ranking contract has a tractable conditional reference. The setting where the solver should gain most, dynamics without a tractable density or a nonlinear pricing equation, is untested.
- *Few seeds and configurations.* Sections 4 and 5.2 use one or two seeds and one size per network. Section 3 uses ten seeds but networks of about 1,200 parameters.
- *Timing.* The solvers trained five at a time on a shared CPU while Monte Carlo ran alone, which favours Monte Carlo. Equal-time comparisons were not run.
- *Fixed parameters and hourly hedging.* Each ranking solver is trained for one week’s calibrated volatilities and correlations; re-estimating them during the week would require retraining or a network that takes them as inputs. We hedged hourly. Faster rebalancing raises the number of hedge requests, which favours the solver, but it also needs a finer training grid, and we did not test it.
- *Small market samples.* Three to six Kalshi holdout dates and eight ranking weeks. Polymarket’s ranking books were too thin to compare quotes, and quote timestamps do not establish fillable hedges.

### 6.3 Conclusion

Deep BSDE solvers price high-dimensional basket options accurately, but for one price at one date plain Monte Carlo is the better tool. Their value is the trained function: one network that returns a value and a hedge at any time and state for microseconds each. That replaces the nested simulations needed for exposure profiles, hedge simulations and quoting, and it prices payoffs without closed forms more accurately than standard approximations. The weekly coin ranking shows the same trade in a live market. The solver becomes a quoting and hedging engine for an eight-asset digital that Monte Carlo handles only with special estimators. It is trained before the market opens and then answers each hedge request in a fraction of a millisecond, an advantage that grows with the rebalancing frequency. The MLP was the better network for this work. The KAN’s better time-0 delta did not survive the move to future states, and it cost about ten times as much to train.

## Reproducibility and data availability

The repository contains both solvers, both networks, the Monte Carlo baselines, the market collectors, result summaries, figures and tests. Raw market records are collected locally from public endpoints. The saved aggregate results are sufficient to render this paper offline. Section 3 reruns with `python -m research.kan_delta` (results from a Colab GPU), Section 4 with `python -m research.bsde.run` jobs and `python -m research.bsde.summarize`, and Section 5.2 with `python -m research.extensions.collect_rank`, `python -m research.bsde.ranking_run` jobs and `python -m research.bsde.ranking_summary`.

## References

- [Breeden, D. T., and Litzenberger, R. H. (1978). Prices of state-contingent claims implicit in option prices. Journal of Business, 51(4), 621–651.](https://doi.org/10.1086/296025)
- [Gatheral, J., and Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces. Quantitative Finance, 14(1), 59–71.](https://arxiv.org/abs/1204.0646)
- [Glasserman, P. (2003). Monte Carlo Methods in Financial Engineering. Springer.](https://doi.org/10.1007/978-0-387-21617-1)
- [Han, J., Jentzen, A., and E, W. (2018). Solving high-dimensional partial differential equations using deep learning. PNAS, 115(34), 8505–8510.](https://www.pnas.org/doi/10.1073/pnas.1718942115)
- [Handal, R., and Hirano, M. (2026). KANHedge: Efficient hedging of high-dimensional options using Kolmogorov–Arnold network-based BSDE solver. arXiv:2601.11097.](https://arxiv.org/abs/2601.11097)
- [Huré, C., Pham, H., and Warin, X. (2020). Deep backward schemes for high-dimensional nonlinear PDEs. Mathematics of Computation, 89(324), 1547–1579.](https://doi.org/10.1090/mcom/3514)
- [Levy, E. (1992). Pricing European average rate currency options. Journal of International Money and Finance, 11(5), 474–491.](https://doi.org/10.1016/0261-5606%2892%2990013-N)
- [Liu, Z., Wang, Y., Vaidya, S., et al. (2024). KAN: Kolmogorov–Arnold networks. arXiv:2404.19756.](https://arxiv.org/abs/2404.19756)
- [Raissi, M. (2018). Forward-backward stochastic neural networks: Deep learning of high-dimensional partial differential equations. arXiv:1804.07010.](https://arxiv.org/abs/1804.07010)
- [Zhou, B. (2025). A Deep Learning Approach for Solving High-Dimensional Pricing and Risk Decision Models. SSRN working paper.](https://ssrn.com/abstract=5846680)
- [Binance public data](https://github.com/binance/binance-public-data) · [Polymarket event](https://polymarket.com/event/best-performing-coin-week-of-november-30-2026) · [Kalshi historical data](https://docs.kalshi.com/getting_started/historical_data) · [Deribit historical trades](https://docs.deribit.com/api-reference/market-data/public-get_last_trades_by_currency_and_time)
