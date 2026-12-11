# Deep BSDE for High-Dimensional Option Pricing and Hedging

**MLP and KAN networks against traditional methods, with an application to prediction markets**

MFE 230D research project · Lex Qiu, Wenyi Ye, Aditya Aryan · December 2026

## Abstract

How does a deep backward stochastic differential equation (Deep BSDE) solver compare with traditional methods for pricing and hedging options on many assets, and does the network inside it matter? We train solvers built on a multilayer perceptron (MLP) and on a Kolmogorov–Arnold network (KAN), and compare them with Monte Carlo, nested Monte Carlo and moment matching on price accuracy, delta accuracy, hedging error and cost. The tests are basket calls and digitals on up to 100 assets, values and hedges at future states of a 50-asset basket, and two prediction-market contracts. We find three things. For a price today, both networks are within 0.4% of the reference, but Monte Carlo is faster, and a right price can come with a delta that is 20% wrong. At 10,000 future states the trained MLP returns values and deltas about 140 times more cheaply than nested Monte Carlo with a comparable hedging error, and it prices a basket without a closed form about 50 times more accurately than moment matching. On Polymarket’s weekly ranking of eight coins, the solver returns all eight prices and 64 hedge ratios in 0.08 milliseconds and, over eight realised weeks, cuts the hedged P&L of a short contract from 31¢ to 11¢ per $1. We conclude that the value of the solver is the trained function, which gives a value and a hedge at any time and state, and not a single price. The MLP was the better network: away from time 0 the KAN matched or trailed it at about ten times the training cost. All experiments assume geometric Brownian motion, use few seeds, and rest on small market samples.

**Keywords** · Deep BSDE, Kolmogorov–Arnold networks, delta hedging, nested Monte Carlo, basket options, digital options, prediction markets

## 1. Introduction

Closed forms and Monte Carlo price most standard derivatives well. They struggle in two places. A payoff on many correlated assets usually has no closed form, and grid methods cannot handle a hundred dimensions. Monte Carlo still gives the price, but only one number for one state: it does not give the hedge along the way, and a value at a future state needs a fresh simulation.

The Deep BSDE solver of [Han, Jentzen and E (2018)](https://www.pnas.org/doi/10.1073/pnas.1718942115) is one answer. It writes the price as a backward stochastic differential equation and trains a neural network to be the hedge, so the price and the hedging strategy come out together. The network is usually an MLP. [Liu et al. (2024)](https://arxiv.org/abs/2404.19756) proposed the KAN, which puts a learnable curve on every connection, and [Handal and Hirano (2026)](https://arxiv.org/abs/2601.11097) used one inside a BSDE hedger for basket options.

Our question is how a Deep BSDE solver with an MLP or a KAN compares with traditional methods. We measure the comparison in four ways: the accuracy of the price, the accuracy of the hedge, the cost, and how these change with the number of assets. The answer depends on what the solver is asked for, so we take the four measures in three settings.

1. *One price today* (Section 4). A controlled benchmark at time 0 follows the settings of [Zhou (2025)](https://ssrn.com/abstract=5846680). Exact references exist, so every error is numerical and the two networks can be compared on equal terms.
2. *Values and hedges at many future states* (Section 5). Exposure profiles, hedge simulations and repeated rebalancing need the value and delta at many future states. There Monte Carlo must nest a simulation inside every state, while a trained solver needs one forward pass.
3. *Real prediction-market contracts* (Section 6). The contracts are digital options. A single-asset threshold contract is a check on option-implied pricing. A weekly ranking of eight coins is a high-dimensional digital without a closed form, and it is the case the solver was built for.

The number of assets in each setting is chosen as follows. Section 4 uses 1, 10 and 100, the cases of Zhou (2025), which run from a closed form to the largest basket in that benchmark. Section 5 uses 10, 50 and 100 for values and deltas at future states, and 10 and 50 for the hedging experiment, whose reference is the most expensive to compute. In Section 6 the contracts fix the number: one index for a Kalshi threshold and eight coins for the Polymarket ranking. The effect of the number of assets is therefore measured in Sections 4 and 5, and Section 6 shows two fixed points.

## 2. Data

Two of the four experiments run on simulated markets and two on market data. Table 1 summarises them, and the rest of this section gives the details that the later sections rely on.

| Experiment | Instruments | Sample | Benchmark |
| --- | --- | --- | --- |
| Section 4 | Call and $1 digital on the average of 1, 10 and 100 assets; spot and strike 100; one year | Simulated | Black–Scholes; Monte Carlo |
| Section 5 | At-the-money calls on a geometric and an arithmetic basket of 10, 50 and 100 assets; strike 100; one year | Simulated; 10,000 future nodes and 1,000 hedging paths | Exact solution; Monte Carlo and nested Monte Carlo |
| Section 6.1 | Kalshi thresholds and ranges on Bitcoin and the S&P 500, with listed options of the same expiry | Bitcoin: 10 dates, February to December 2026, 154 contracts. S&P 500: 14 trading days, October and November 2026, 224 contracts | Kalshi midpoints; official settlement |
| Section 6.2 | Polymarket weekly ranking of eight coins, eight $1 contracts a week | 8 settled weeks, October 12 to November 30, 2026, hourly; 500 simulated weeks | Conditional Monte Carlo; realised winner and path |

Table 1. The four experiments: instruments, samples and benchmarks.

### 2.1 Simulated markets

In both simulated markets the assets follow the geometric Brownian motion of equation (1) under the pricing measure, with an interest rate of 5% and a maturity of one year. Log returns are drawn from their exact normal distribution over each time step, so the simulated prices carry no discretisation error. Every training batch uses newly drawn paths, and every evaluation uses paths that the solver has not seen.

*Benchmark market (Section 4).* Following Zhou (2025), all assets start at 100 and share one volatility and one pairwise correlation. There are three cases: one asset with volatility 20%; ten assets with volatility 20% and correlation 0.3; and 100 assets with correlation 0.2 and a volatility that varies through the year, σ(t) = 0.20 + 0.05 sin(2πt). In each case we price a call on the arithmetic average of the terminal prices, struck at 100, and a $1 digital that pays if the average ends above 100. The time grid has 40 steps for one asset and 50 otherwise. The reference price is the Black–Scholes formula for one asset and Monte Carlo with 500,000 antithetic pairs for the baskets. The reference delta is the Black–Scholes delta for one asset and, for the baskets, the conditional Monte Carlo estimator of Section 3.3.1 with 200,000 draws. Hedging error is measured on 4,096 new paths.

*Heterogeneous market (Section 5).* Volatilities range from 10% to 60% across assets, and correlations come from one factor with loadings $\beta_i$ between 0.2 and 0.9, so that $\rho_{ij} = \beta_i\beta_j$. All assets start at 100 and there are 20 rebalancing dates. The options are at-the-money calls, struck at 100, on the geometric and on the arithmetic average of 10, 50 and 100 assets. The geometric basket has an exact value and delta at every date and state. The arithmetic basket has neither, and in this market it is visibly non-lognormal. Experiment 1 evaluates 500 scenario paths at all 20 dates, which gives 10,000 future nodes. Experiment 2 hedges along 1,000 new paths, with Monte Carlo from 2²² antithetic pairs as the reference price and nested Monte Carlo with 10,000 inner paths as the reference hedge.

### 2.2 Kalshi contracts and listed options

A Kalshi threshold contract pays $1 if its reference index settles above a level $K$, and a range contract pays $1 if the index settles between two levels. We pair each contract with listed options on the same underlying that expire at the same time.

*Bitcoin.* The sample is ten dates, each the first day of a month between February and December 2026. On each date we take the Kalshi thresholds on the Bitcoin price at 08:00 UTC whose level lies within 1.25% of the spot index, and the Deribit options that expire at 08:00 UTC on the same day. Both sets of quotes are taken at 07:30 UTC, thirty minutes before expiry. This gives 154 threshold contracts. The two markets do not settle on the same number: Kalshi uses a 60-second average of the CF Benchmarks BRTI index and Deribit a 30-minute average of its own index.

*S&P 500.* The sample is 14 trading days in October and November 2026. On each day we take one morning snapshot of the PM-settled SPXW options that expire at that day’s 4:00 p.m. close, with strikes within 5% of the index, and the Kalshi thresholds and ranges on the same close whose level, or range midpoint, lies within 2% of the index. The forward is implied from put–call parity. This gives 154 thresholds and 70 ranges, and every outcome is checked against the official close. [Author to confirm: provider of the SPXW quotes]

*Sample split.* Kalshi quotes are never used to calibrate a model. Models are compared on a holdout that begins on September 1, 2026 for Bitcoin (3 dates, 27 two-sided quotes) and on November 9 for the S&P 500 (6 dates, 66 threshold and 26 range quotes).

### 2.3 Polymarket ranking contracts

Each week Polymarket lists eight $1 contracts, one for each of BTC, ETH, SOL, XRP, DOGE, BNB, HYPE and ZEC. The contract of the coin with the highest return from Monday 00:00 UTC to the following Monday pays $1. Returns are measured on Binance spot prices, and on the perpetual future for HYPE. The sample is the eight weeks that opened between October 12 and November 30, 2026, all of which have settled.

We use hourly Binance prices in two windows. The 26 days before a week opens are used to estimate that week’s volatilities and correlations, and the 168 hours of the week itself are used only for evaluation. For each week the realised winner computed from these prices matches Polymarket’s payout. Polymarket’s own quotes are not used as a benchmark. The archived hourly midpoints of the eight contracts sum to between $2.7 and $4.0 instead of $1, most sit near 50¢, and the eight weeks record seven trades before the last six hours.

A separate experiment uses no market path. We simulate 500 weeks at hourly steps from the model calibrated to the week of November 30, the most recent and most volatile, which gives 84,000 hourly nodes.

## 3. Method

Section 3 has three parts, shown in Figure 1. Section 3.1 states the problem: one equation whose unknowns are the price and the hedge. Section 3.2 solves it. Sections 3.2.1 and 3.2.2 are two solvers for the same equation, the first for a price today and the second for the price at every future state, and Section 3.2.3 describes the neural network that sits inside either of them, an MLP or a KAN. Section 3.3 says how the answers are judged: the traditional methods and reference values we compare with (Section 3.3.1), and the measures we report (Section 3.3.2). Two solvers and two networks give four combinations, and all four are run.

![Map of Section 3](figures/method_map.png)

Figure 1. The map of Section 3: one equation, two solvers that share a choice of network, and the yardsticks for judging them.

Note. Arrows from Section 3.1 mean that both solvers solve its equation. Arrows from Section 3.2.3 mean that either network can be placed in either solver.

### 3.1 What a BSDE is, and why price with one

This subsection states the problem that the rest of Section 3 solves. A derivative’s price is usually written as the solution of a partial differential equation (PDE), the Black–Scholes equation and its multi-asset versions. The equation is solved backwards in time. The value at expiry is known, because it is the payoff, and the value today is the unknown. Finite-difference methods solve it on a grid of asset prices. With $d$ assets and $m$ grid points per asset the grid has $m^d$ nodes, so the method stops being usable beyond three or four assets. This is the curse of dimensionality, and it is the starting point of Zhou (2025).

A *backward stochastic differential equation* (BSDE) states the same problem along random paths instead of on a grid ([Pardoux and Peng, 1990](https://doi.org/10.1016/0167-6911%2890%2990082-6); [El Karoui, Peng and Quenez, 1997](https://doi.org/10.1111/1467-9965.00022)). An ordinary stochastic differential equation starts from a known value today and runs forward. A BSDE fixes the value at the end and asks for two processes: $Y$, which must arrive at that value, and $Z$, which says how $Y$ has to respond to each random shock on the way.

$$ Y_t = g(X_T) + \int_t^T f(s, X_s, Y_s, Z_s)\,ds - \int_t^T Z_s \cdot dW_s $$

Here $X$ is the forward process (the asset prices), $g$ the terminal condition (the payoff) and $f$ a given function called the driver. For an option, $Y$ is the price and $Z$ is the hedge. The price and the hedge are found together, which is the first reason to write the problem this way.

In our setting the equation is simple. There are $d$ assets with prices $S^i$. Under the pricing measure each grows at the rate $r$ and follows geometric Brownian motion with volatility $\sigma_i(t)$, driven by correlated Brownian motions $B^i$:

$$ \dfrac{dS_t^i}{S_t^i} = r\,dt + \sigma_i(t)\,dB_t^i, \qquad d\langle B^i, B^j\rangle_t = \rho_{ij}\,dt, \qquad i = 1,\ldots,d \tag{1} $$

Let $V(t, S)$ be the price of a European claim with payoff $g$ at expiry $T$, and $V_0$ its price today. Take $Y$ to be the discounted price. It is a martingale, so the driver is zero, and at expiry the BSDE reads

$$ e^{-rT} g(S_T) = V_0 + \int_0^T \sum_{i=1}^{d} \Delta_t^i \, d\left(e^{-rt} S_t^i\right), \qquad \Delta_t^i = \dfrac{\partial V}{\partial S^i}(t, S_t) \tag{2} $$

Equation (2) is a hedging statement. Start with $V_0$, hold $\Delta^i$ shares of each asset, and the account ends at the payoff on every path. It has two unknowns: the number $V_0$ and the function $\Delta$. A Deep BSDE solver searches for the pair that makes (2) hold on simulated paths, with a neural network standing for the function. Three properties of this form matter for what follows.

1. *Paths, not grids.* A simulated path of $d$ assets costs $d$ numbers per time step, so the work grows in proportion to $d$ and not as $m^d$.
2. *No training data.* The solver is never shown a price or a delta. The only training signal is how far the simulated hedge misses the simulated payoff. A network fitted to prices from a traditional method, the usual “fast pricing engine”, cannot be built where the traditional method cannot produce the prices. Zhou (2025) makes this point against that approach.
3. *It extends to nonlinear pricing.* With different borrowing and lending rates, funding costs or the valuation adjustments (XVA) that Zhou computes, the driver $f$ depends on $Y$ and $Z$. The price is then no longer a plain expectation and Monte Carlo has no direct estimator, while the solver changes only its loss. We do not test this case (Section 7.2).

For the linear problems in this paper Monte Carlo also escapes the curse of dimensionality, because it too works along paths. The grid argument therefore does not settle the comparison with Monte Carlo. Sections 4 to 6 do.

*Notation.* The same symbols are used throughout. $V$ is the true price and $V_0$ its value today, $\Delta$ the true delta, and $Z$ the control defined in Section 3.2.1. A hat marks what a network has learned: $\hat{V}_0$, $\hat{V}$, $\hat{\Delta}$ and $\hat{Z}$. The networks take as input the log returns $x^i = \ln(S^i / S_0^i)$, with $\bar{x}$ their average over assets. Time is cut into $N$ steps of length $\Delta t = T/N$ at dates $t_k$, and $\xi$ are standard normal draws.

### 3.2 Solving the equation

This section gives two numerical methods for equation (2) and the networks they use. Both methods make the same three substitutions: the unknowns become trainable objects, the integral becomes a sum of hedge gains $G_k$ over the time steps, and the requirement that the equation hold on every path becomes a squared error averaged over simulated paths. Table 2 sets them side by side.

| In equation (2) | Terminal-loss solver (Section 3.2.1) | Value-and-hedge solver (Section 3.2.2) |
| --- | --- | --- |
| The price today, $V_0$ | A trainable number $\hat{V}_0$ | The value network at the start, $\hat{V}(t_0, x_0)$ |
| The price at later states, $V(t, S)$ | Not learned | The value network $\hat{V}(t, x)$ |
| The hedge, $\Delta$ | A network for the control, $\hat{Z}$ | A network for the delta, $\hat{\Delta}$ |
| The integral of hedge gains | The sum of $G_k$ in (7) | The sum of $G_k$ in (11) |
| Holds on every path | Loss (8) | Loss (12) |

Table 2. How each solver turns equation (2) into something that can be trained.

#### 3.2.1 The terminal-loss solver

This is the first method. The terminal-loss solver is the original method of Han, Jentzen and E, and the one behind Zhou’s benchmark, which is why Section 4 uses it. It learns today’s price and the hedge and nothing else. That is enough when one price is wanted, and it needs only one network.

*The equation in the benchmark market.* The market of Section 4 has one volatility $\sigma(t)$ and one correlation $\rho$ for all assets. Each asset is then hit by a shock common to all and a shock of its own, $B^i = \sqrt{\rho}\,W^0 + \sqrt{1-\rho}\,W^i$ with independent Brownian motions $W^0, \ldots, W^d$. Substituting this and (1) into (2) gives the same equation with one term per shock:

$$ e^{-rT} g(S_T) = V_0 + \int_0^T \left( Z_t^0\,dW_t^0 + \sum_{i=1}^{d} Z_t^i\,dW_t^i \right) \tag{3} $$

$$ Z_t^0 = e^{-rt}\,\sigma(t)\sqrt{\rho}\,\sum_{i=1}^{d} S_t^i \Delta_t^i, \qquad Z_t^i = e^{-rt}\,\sigma(t)\sqrt{1-\rho}\;S_t^i \Delta_t^i \tag{4} $$

$Z$ is the control. It is the hedge $\Delta$ of (2) measured in different units: the discounted dollar exposure to each shock in place of a number of shares. $Z^0$ is the exposure to the common shock and $Z^i$ the exposure to asset $i$’s own shock. The original method of Han, Jentzen and E is written in terms of $Z$, and we keep that form.

*Simulated paths.* With the log returns $x^i$ the model (1) is simulated exactly:

$$ x_{k+1}^i = x_k^i + r\,\Delta t - \dfrac{v_k}{2} + \sqrt{v_k}\left(\sqrt{\rho}\,\xi_k^0 + \sqrt{1-\rho}\,\xi_k^i\right), \qquad v_k = \int_{t_k}^{t_{k+1}} \sigma^2(u)\,du \tag{5} $$

*The network.* One network $\mathcal{N}_\theta$ is shared by all assets. For asset $i$ at step $k$ it sees the asset’s log return, the average log return and the time, and returns a vector of features $h_k^i$. Two linear read-outs turn the features into the controls:

$$ h_k^i = \mathcal{N}_\theta\left(x_k^i,\; \bar{x}_k,\; t_k\right), \qquad \hat{Z}_k^i = \dfrac{1}{d}\left(w_{\mathrm{own}} \cdot h_k^i + b_{\mathrm{own}}\right), \qquad \hat{Z}_k^0 = w_{\mathrm{com}} \cdot \bar{h}_k + b_{\mathrm{com}} \tag{6} $$

Sharing the network is what lets the same 1,200 parameters serve 1 asset or 100: the assets are interchangeable, so one rule fits them all.

*The loss.* Over step $k$ the Brownian increments are $\sqrt{\Delta t}\,\xi_k$, so the integral in (3) becomes a sum of step gains:

$$ G_k = \sqrt{\Delta t}\left(\hat{Z}_k^0\,\xi_k^0 + \sum_{i=1}^{d} \hat{Z}_k^i\,\xi_k^i\right) \tag{7} $$

Training minimises the squared gap between the two sides of (3) at expiry, which gives the solver its name:

$$ L(\hat{V}_0, \theta) = \mathbb{E}\left[\left(\hat{V}_0 + \sum_{k=0}^{N-1} G_k - e^{-rT} g(S_T)\right)^2\right] \tag{8} $$

The loss is zero only when $\hat{V}_0 = V_0$ and $\hat{Z} = Z$. Algorithm 1 gives the procedure.

```
Input    payoff g, time steps N, batch size M = 128, network (MLP or KAN), training steps J
Start    V0 ← average of discounted g over one simulated batch;  θ ← random
for j = 1 … J:
    draw ξ0[k] and ξ[i,k] ~ N(0,1) for every step k, asset i and path
    x[i] ← 0 for every asset;   total gain ← 0
    for k = 0 … N−1:
        h[i] ← network(x[i], mean(x), t_k)            same network for every asset
        Z[i] ← (w_own·h[i] + b_own) / d               control on asset i’s own shock
        Z0   ← w_com·mean(h) + b_com                  control on the common shock
        G_k  ← √Δt · (Z0·ξ0[k] + Σ_i Z[i]·ξ[i,k])     hedge gain of step k, equation (7)
        total gain ← total gain + G_k
        x[i] ← x[i] + r·Δt − v_k/2 + √v_k·(√ρ·ξ0[k] + √(1−ρ)·ξ[i,k])       equation (5)
    loss ← average over the M paths of (V0 + total gain − discounted g)²    equation (8)
    update (V0, θ) with one Adam step; learning rate 0.003 falling to 0.0003 on a cosine curve
Return   the price V0 and the controls Z0, Z[i] at every step
```

Algorithm 1. Training the terminal-loss solver. V0, Z0 and Z[i] are the learned price and controls.

*Reading the delta back.* The solver returns controls. Inverting (4) turns them back into deltas. With every asset at the same price $S$ and $\sigma_k = \sqrt{v_k / \Delta t}$ the volatility over step $k$, the own-shock controls give the sum of the deltas,

$$ \sum_{i=1}^{d} \hat{\Delta}_k^i = \dfrac{e^{r t_k}}{S\,\sigma_k\sqrt{1-\rho}}\sum_{i=1}^{d} \hat{Z}_k^i \tag{9} $$

and the common-shock control gives a second estimate of the same number:

$$ \sum_{i=1}^{d} \hat{\Delta}_k^i = \dfrac{e^{r t_k}}{S\,\sigma_k\sqrt{\rho}}\;\hat{Z}_k^0 \tag{10} $$

Two details matter in practice. Call payoffs are divided by 10 during training so that calls and digitals have losses of similar size; the formulas here are written without that scaling. And $\hat{V}_0$ starts at a Monte Carlo average of one batch, so the first steps are spent on the hedge and not on finding the level of the price.

#### 3.2.2 The value-and-hedge solver

This is the second method, which solves the same equation (2) and also learns the price at every state. The terminal-loss solver gives $\hat{V}_0$ for one starting state. It cannot say what the option is worth three months later at other prices, because it never learns $V(t, S)$. Sections 5 and 6 need exactly that, so the second solver learns one more object. It has two networks: $\hat{V}(t, x)$ for the price at every state and $\hat{\Delta}(t, x)$ for the delta, in shares as in (2).

The hedge gain over step $k$ is the delta times the realised change in discounted prices:

$$ G_k = \sum_{i=1}^{d} \hat{\Delta}^i(t_k, x_k)\left(e^{-rt_{k+1}} S^i_{t_{k+1}} - e^{-rt_k} S^i_{t_k}\right) \tag{11} $$

This is the step gain of (7) written in shares and price changes instead of controls and shocks. The two agree as the step shrinks. The loss has a global and a local part, with $\hat{V}_k = \hat{V}(t_k, x_k)$ and the payoff in place of $\hat{V}_N$ at expiry:

$$ L = \mathbb{E}\left[\left(\hat{V}_0 + \sum_{k=0}^{N-1} G_k - e^{-rT} g(S_T)\right)^2\right] + \mathbb{E}\left[\sum_{k=0}^{N-1}\left(e^{-rt_{k+1}} \hat{V}_{k+1} - e^{-rt_k} \hat{V}_k - G_k\right)^2\right] \tag{12} $$

The global term is the terminal loss (8) again, as in Han, Jentzen and E. It trains $\hat{\Delta}$ to hedge on the rebalancing dates themselves. The local term is new. It asks that over every single step the change in the discounted value equal the hedge gain, which is the one-step martingale property used by [Raissi (2018)](https://arxiv.org/abs/1804.07010) and [Huré, Pham and Warin (2020)](https://doi.org/10.1090/mcom/3514). It pins down $\hat{V}$ at every intermediate state. Algorithm 2 gives the procedure.

```
Input    payoff g, dates t_0 … t_N, networks V and Δ (MLP or KAN), batch M, steps J
for j = 1 … J:
    simulate M paths x_0 … x_N of the model, with x_0 = 0
    for every path and date k:
        V_k ← V(t_k, x_k);   Δ_k ← Δ(t_k, x_k)
        G_k ← Σ_i Δ_k[i] · (discounted S_i at k+1 − discounted S_i at k)    equation (11)
    V_N ← g(x_N)
    global ← mean over paths of (V_0 + Σ_k G_k − discounted g)²
    local  ← mean over paths of Σ_k (discounted V_{k+1} − discounted V_k − G_k)²
    update V and Δ with one Adam step on global + local (one-cycle learning rate)
Return   V and Δ, which can be evaluated at any (t, x)
```

Algorithm 2. Training the value-and-hedge solver. V and Δ are the two networks.

The delta network uses the payoff’s form but no pricing formula. A basket payoff depends on the assets only through the basket level $\bar{S}$, so by the chain rule the hedge lies mostly along $\partial \bar{S} / \partial S^i$. For baskets we set

$$ \hat{\Delta}^i(t, x) = \alpha(t, x)\,\dfrac{\partial \bar{S}}{\partial S^i} + 0.3\,\dfrac{\eta_i(t, x)}{d} \tag{13} $$

where $\alpha$ is a learned basket delta and $\eta$ a small learned per-asset correction. Both networks also see the basket’s standardised log-moneyness. Section 6.2 adapts the same idea to the ranking contract.

#### 3.2.3 Two networks: MLP and KAN

Both solvers contain a neural network, and this subsection describes the two kinds we compare. Either kind can serve as $\mathcal{N}_\theta$ in (6) and as $\hat{V}$ and $\hat{\Delta}$ in Section 3.2.2. The MLP mixes its inputs with weight matrices and applies one fixed curve, SiLU, to every unit. With two hidden layers and input vector $u$:

$$ \mathcal{N}_{\mathrm{MLP}}(u) = \mathrm{silu}\left(W_2\,\mathrm{silu}\left(W_1 u + b_1\right) + b_2\right), \qquad \mathrm{silu}(u) = \dfrac{u}{1+e^{-u}} \tag{14} $$

The KAN works the other way round. Every connection from input $p$ to output $q$ has its own learnable curve $\phi_{qp}$, and an output $y_q$ is the sum of the curves arriving at it:

$$ y_q = b_q + \sum_{p}\phi_{qp}(u_p), \qquad \phi_{qp}(u) = w_{qp}\,\mathrm{silu}(u) + \sum_{m} c_{qpm}\,\psi_m(u) \tag{15} $$

In the MLP what is learned is how to mix the inputs. In the KAN what is learned is the shape of each curve, and a curve can be plotted (Section 4.5). The $\psi_m$ are cubic B-splines on a uniform grid. In Section 4 the networks are matched in size: an MLP with two hidden layers of width 32 (1,251 parameters) and a KAN with two layers of width 10 on five grid intervals (1,213). In Sections 5 and 6 the MLP has three hidden layers of width 64 and the KAN two layers of width 16 on eight intervals. Loss, optimiser, batches and seeds are the same for both networks.

### 3.3 Judging the answers

A solver’s output is judged in two steps: against what it is compared, and on which measures.

#### 3.3.1 Traditional baselines and references

This subsection lists what the solvers are compared with: three traditional methods, and the reference values that count as the right answer. *Monte Carlo* samples terminal states exactly with antithetic pairs and estimates the delta pathwise. *Nested Monte Carlo* values a future state by running $K$ fresh inner paths from it. Drawing the terminal state in one exact step is the cheapest nested scheme. The stepped variant simulates every remaining date, as a path-dependent payoff or a model without an exact transition requires. *Moment matching* ([Levy, 1992](https://doi.org/10.1016/0261-5606%2892%2990013-N)) replaces the arithmetic basket by a lognormal with the same first two moments and differentiates the resulting Black formula. For indicator payoffs the pathwise delta is zero, so Section 6.2 uses the *likelihood-ratio* delta and, as the reference, *conditional Monte Carlo*, which integrates one Gaussian shock analytically.

The time-0 basket deltas of Section 4 also need a reference. By *delta* we mean there the sum of the per-asset deltas, the change in price when every asset rises by $1. Fix each asset’s own shocks $\xi^i$ over the year. With $T = 1$ and every asset starting at $S_0$, what is left of the basket level at expiry is one lognormal variable in the common shock $\xi^0$:

$$ \bar{S}_T = S_0\,A\,e^{\lambda\,\xi^0}, \qquad A = \dfrac{1}{d}\sum_{i=1}^{d}\exp\left(r - \dfrac{v}{2} + \sqrt{v(1-\rho)}\,\xi^i\right), \qquad \lambda = \sqrt{v\rho}, \qquad v = \int_0^1 \sigma^2(t)\,dt \tag{16} $$

Given $A$, the delta is a Black–Scholes expression, which we average over 200,000 draws of the $\xi^i$. With $\Phi$ the standard normal distribution function, $\Phi'$ its density and the strike equal to $S_0$:

$$ \sum_{i} \Delta_0^i = e^{-r}\,\mathbb{E}\left[A\,e^{\lambda^2/2}\,\Phi(q+\lambda)\right] \;\;\mathrm{(call)}, \qquad \sum_{i} \Delta_0^i = e^{-r}\,\mathbb{E}\left[\dfrac{\Phi'(q)}{S_0\,\lambda}\right] \;\;\mathrm{(digital)}, \qquad q = \dfrac{\ln A}{\lambda} \tag{17} $$

For the 100-asset call this gives 0.7211. Bumping every price and repricing gives 0.7213.

All CPU timings in Sections 5 and 6 come from one 10-core laptop. The solvers trained five at a time with two threads each, while each Monte Carlo baseline ran with eight threads, so the timing comparison favours Monte Carlo.

#### 3.3.2 What we measure

This subsection defines the measures on which every method is scored. The value-and-hedge solver outputs deltas directly. For the terminal-loss solver we report (9) for one asset, where there is no common shock, and (10) for baskets.

A delta at one state does not say how good the hedge is along a path. For that we hold the hedge on paths not used in training and look at what is left of the risk. In Section 4 this is a ratio, where 0 is a perfect hedge and 1 is no hedge:

$$ \mathrm{hedging\ error} = \dfrac{\mathrm{sd}\left(e^{-rT} g(S_T) - \sum_k G_k\right)}{\mathrm{sd}\left(e^{-rT} g(S_T)\right)} \tag{18} $$

In Sections 5 and 6 we report the numerator directly, as the standard deviation of the hedged P&L of a short position. Table 3 lists every measure.

| Measure | Definition and purpose |
| --- | --- |
| Price or value error | Gap to the reference at time 0 (price) or at future nodes (value), as a percentage of the reference or in cents per $1. |
| Delta error | The same gap for the hedge ratio. A solver can price well and hedge badly, so we check both. |
| Hedging error | Equation (18), or the standard deviation of the hedged P&L. It judges the hedge along whole paths. Lower is better. |
| Cost | Training time, seconds per node once trained, and response time for one state. They are paid at different times, so we report them separately. |
| Statistical test | Section 4: Wilcoxon signed-rank test across ten seeds that share simulated paths. Sections 5 and 6: paired bootstrap intervals on the same hedging paths. |

Table 3. What we report, and why.

## 4. Today’s Price: A Controlled Benchmark

Sections 4 to 6 follow one question: when is a Deep BSDE solver worth using to price and hedge? We begin where the answer is easiest to check, with one price today. Exact references exist for it, so every error of the solver can be measured, and the two networks can be set directly against Black–Scholes and Monte Carlo.

Section 4.1 gives the training settings. Section 4.2 compares prices and deltas at time 0, and Section 4.3 follows the hedge along whole paths. Section 4.4 compares cost. Section 4.5 then takes up the one result these comparisons leave unexplained: a delta that is wrong beside a price that is right.

### 4.1 Training settings

The cases, payoffs and references are those of the benchmark market in Section 2.1. The terminal-loss solver is trained on batches of 128 paths with ten seeds, for 400 steps and for 2,000 steps, on a GPU.

### 4.2 Prices do not separate the networks; deltas do

| Payoff, assets | Price, MLP | Price, KAN | Delta, MLP, 400 steps | Delta, KAN, 400 steps | Delta, MLP, 2,000 steps | Delta, KAN, 2,000 steps |
| --- | --- | --- | --- | --- | --- | --- |
| Call, 1 | 0.13% | 0.11% | 0.7% | 0.5% | 0.5% | 0.8% |
| Call, 10 | 0.12% | 0.08% | 0.9% | 0.7% | 0.7% | 0.7% |
| Call, 100 | 0.17% | 0.12% | 22.6% | 19.1% | 19.4% | 2.2% |
| Digital, 1 | 0.15% | 0.11% | 2.7% | 6.0% | 6.2% | 4.4% |
| Digital, 10 | 0.22% | 0.23% | 1.9% | 3.3% | 6.1% | 1.9% |
| Digital, 100 | 0.18% | 0.20% | 19.5% | 18.8% | 23.1% | 5.0% |

Table 4. Prices do not separate the networks; deltas do. Mean absolute error across ten seeds as a percentage of the reference. Basket deltas are read from the common-shock control (10).

Note. Price errors are after 2,000 steps; after 400 steps they are 0.11–0.35% for both networks. Sources: `empirical_results/kan_delta_gpu_400steps.json` and `kan_delta_gpu_2000steps.json`.

Every price is within 0.4% of its reference, and the error does not grow with the number of assets. The paired test finds no difference between the networks in ten of the twelve price cells (p > 0.05). In the other two the KAN is ahead by 0.03–0.04 percentage points. With the same seed both networks see the same simulated paths, and the noise in those paths is most of the price error.

The delta is another matter. In the 100-asset cases both networks overstate it by about 20% after 400 steps, in every seed, while the price is right. Training five times longer leaves the MLP where it was, 19% too high for the call and 23% for the digital. It brings the KAN to within 2–5%, in all ten seeds and for both payoffs (p = 0.002). In one and ten dimensions the call deltas of both networks are within 1%. Digital deltas are noisier, and at 400 steps the MLP is the closer of the two in the one- and ten-asset cases.

### 4.3 The KAN leaves less hedging error

Delta error looks at one moment. Hedging error (18) follows the controls along whole paths. On that measure the KAN is lower than the MLP in eleven of twelve comparisons, each time significantly (p < 0.05). The twelfth, the ten-asset digital at 2,000 steps, is a tie at 0.45. At 2,000 steps the KAN’s hedging error is 25% lower for the ten-asset call and 34% lower for the 100-asset call.

![Delta error and hedging error by case, network and training length](figures/kan_delta.png)

Figure 2. The KAN’s hedge leaves less risk than the MLP’s in eleven of twelve comparisons.

Note. Left: delta error from Table 4. Right: standard deviation of the hedged payoff divided by the unhedged one, on 4,096 held-out paths. Ten seeds, Colab GPU.

Digitals are hard for both networks. Hedging removes 81–91% of a call’s standard deviation and 41–63% of a digital’s, because the digital payoff jumps at the strike.

### 4.4 For a price today, Monte Carlo is faster

Training time grows with the number of assets. On the GPU a 2,000-step fit takes the MLP 5–29 seconds and the KAN 10–98, so the KAN costs 1.9–3.5 times as long at equal steps. We did not run the comparison at equal time. In a check with one seed, the MLP’s ten-asset delta under time-varying volatility did converge, after 8,000 steps.

Direct simulation beats both for a price. On one CPU the 100-asset digital took 106 seconds to fit and 1.3 seconds to price by Monte Carlo. A European price today is a plain expectation, which is the case Monte Carlo handles best.

### 4.5 Why the delta can be wrong when the price is right

The comparison so far leaves one result unexplained. Both networks price every case within 0.4%, and yet in the 100-asset case their delta at time 0 is about 20% off. How can the price be right when the hedge is not? To answer, we look inside the trained networks in three ways. Every plot in this subsection comes from one seed.

#### 4.5.1 Does the learned delta have the right shape?

Each curve in Figure 3 is computed in the same way. We fix a date $t_k$ and take 71 spot prices $s_j$ evenly spaced from 70 to 140. At each one we evaluate the network at $x = \ln(s_j / S_0)$, read its control $\hat{Z}_k(s_j)$, and convert it to a delta with (9), which for one asset is $\hat{\Delta}(t_k, s_j) = e^{r t_k}\hat{Z}_k(s_j) / (s_j\,\sigma)$. The black curve is the Black–Scholes delta $\Delta_{\mathrm{BS}}$ at the same date and the same spot: $\Phi(d_1)$ for the call and $e^{-r\tau}\Phi'(d_2)/(s\,\sigma\sqrt{\tau})$ for the digital, with $\tau = T - t$ the time left. The networks are those trained for 2,000 steps on the one-asset call and digital, and the two dates are $t = 0.5$ and $t = 0.9$. The figure shows the whole range from 70 to 140. The error is measured only on the $n$ spots between 85 and 120, where most training paths travel:

$$ \mathrm{RMSE}(t_k) = \sqrt{\dfrac{1}{n}\sum_{85 \leq s_j \leq 120}\left(\hat{\Delta}(t_k, s_j) - \Delta_{\mathrm{BS}}(t_k, s_j)\right)^2} $$

![One-asset delta against the spot price for a call and a digital](figures/kan_interpret_shape.png)

Figure 3. Learned delta against the spot price for one asset: the call (left) and the digital (right).

Note. Solid lines are $t = 0.5$ and dashed lines $t = 0.9$. Black is the exact Black–Scholes delta. One seed. Source: `empirical_results/kan_interpret.json`.

Yes. Both networks learned the right shape: an S-curve from 0 to 1 for the call and, for the digital, a bump near the strike that grows taller and narrower towards expiry. The hedge is therefore not an artefact that happens to price well. The networks separate where the shape is sharpest. At $t = 0.9$ the digital’s exact delta peaks at 0.063; the KAN reaches 0.056 and the MLP 0.044. Between 85 and 120 the KAN’s RMSE for the digital is about a third of the MLP’s at both dates, 0.0010 against 0.0034 at $t = 0.5$ and 0.0038 against 0.0111 at $t = 0.9$. For the call the two are close at $t = 0.5$, and the KAN’s RMSE is about half the MLP’s at $t = 0.9$. Below 80 and above 130, where few training paths go, the KAN’s curve wobbles more than the MLP’s. These are observations from a single seed.

#### 4.5.2 Where in time does the error sit?

The 20% error appeared only in the 100-asset case, which differs from the others in two ways: it has more assets, and its volatility changes through the year. To separate the two we run a controlled comparison. We keep ten assets and give them the volatility of the 100-asset case, $\sigma(t) = 0.20 + 0.05\sin(2\pi t)$, and we train each network for 400 steps and for 8,000 steps. At each of 25 dates $t_k$ we set every asset to 100, read the common-shock control, and turn it into a delta with (10), $\sum_i \hat{\Delta}_k^i = e^{r t_k}\hat{Z}_k^0 / (S\,\sigma_k\sqrt{\rho})$. The reference is conditional Monte Carlo at the same date. Reading the figure needs one fact about the loss. Write $G_k^{*}$ for the step gain under the true control. Up to the error from using discrete time steps, the loss (8) is the sum of two terms:

$$ L = \left(\hat{V}_0 - V_0\right)^2 + \mathbb{E}\left[\left(\sum_{k=0}^{N-1}\left(G_k - G_k^{*}\right)\right)^2\right] $$

The first term is the squared error of the price. The second is the error of the hedge, added up along the path. They separate because each step gain multiplies a fresh shock and so has mean zero whatever the control is: a wrong hedge adds noise around the price and does not move it. The price term involves one number and can reach zero early. The hedge term involves a function of time and state and takes longer.

![At-the-money delta through time for a ten-asset call under time-varying volatility](figures/kan_interpret_time.png)

Figure 4. At-the-money delta through time for a ten-asset call under time-varying volatility: MLP (left), KAN (middle) and the volatility path (right).

Note. Dotted lines are 400 training steps and solid lines 8,000. Black is the conditional Monte Carlo reference. Every asset is at 100 at each date. One seed.

It sits in the shape of the control through time. By (4) the true control is proportional to volatility, so it rises to a peak near $t = 0.25$ and falls to a trough near $t = 0.75$. After 400 steps both networks have its average level and its downward trend, but as a nearly straight line: they miss the rise to the peak and the fall to the trough. Because (10) divides the control by $\sigma_k$, a straight line gives a delta that is wrong date by date. For the MLP it is 23% too high at $t = 0$, 9% too low at the peak, about right at $t = 0.5$ and 19% too high at the trough, and the KAN’s numbers are almost the same. These are errors at single dates. Table 4 reports the first of them, the error at $t = 0$, which is the largest. Averaged over the 25 dates the gap is smaller, 10% for the MLP and 9% for the KAN. After 8,000 steps both networks follow the wave more closely. The average gap falls to 7% for the MLP and 4% for the KAN, and the error at $t = 0$ falls to 5% and 1%. So the MLP’s delta does improve when it is trained long enough, and the finding of Table 4 that only the KAN corrects its delta is a statement about 2,000 steps. The cause of the error is the volatility path and not the number of assets: ten assets reproduce it, and ten assets with constant volatility have call deltas within 1% (Table 4).

#### 4.5.3 What does a KAN connection show?

Figure 5 has ten lines because the first layer of the KAN has ten outputs. Take one of them, output $q$. By (15) its connection from the log return carries a function of one variable, $\phi_{q1}(u) = w_{q1}\,\mathrm{silu}(u) + \sum_m c_{q1m}\,\psi_m(u)$, where input 1 is the log return $x = \ln(s / S_0)$. At each of 201 spot prices $s$ from 60 to 165 we compute this function and subtract its value at the strike, which equals $S_0 = 100$:

$$ \tilde{\phi}_q(s) = \phi_{q1}\left(\ln(s / S_0)\right) - \phi_{q1}(0), \qquad q = 1, \ldots, 10 $$

The subtraction removes a constant that the bias of the layer absorbs anyway. It makes every line pass through zero at the strike, so that the shapes can be compared. The ten lines are the ten connections that leave the log-return input. The first layer has twenty more connections, from the average log return and from time, which are not shown. The network is the KAN trained on the one-asset digital.

![The ten first-layer KAN curves that take the price as input](figures/kan_interpret_edges.png)

Figure 5. The ten first-layer KAN curves of the price, each shifted to pass through zero at the strike.

Note. KAN trained on the one-asset digital. One seed.

It shows which connections the network relies on, and little more. The ten curves are smooth and close to straight lines over this range, and they differ mainly in slope. Three of them span a range of 1.0 to 2.3 across the plot, and the other seven less than 0.35. In this seed, three connections carry most of the first layer’s dependence on price. A straight line cannot make a bump, so we infer that the peak of the digital’s delta is formed in the second layer, from combinations of these outputs. The figure does not show the second layer, so this is an inference from the shapes and not a measurement. The statement is about the first layer of one seed. An MLP has no plot of this kind, because a single weight has no shape.

> **What Section 4 shows.** For one price today, Monte Carlo is the better tool. Both networks price within 0.4% of the reference, but Monte Carlo is one to two orders of magnitude faster. The two networks differ in the hedge and not in the price: under time-varying volatility the delta at time 0 is about 20% off, and at 2,000 steps only the KAN has corrected it. Given 8,000 steps the MLP’s delta improves too in a one-seed check. The KAN also leaves less hedging error, at two to three times the training time.

## 5. Values and Hedges Away From Time 0

Section 4 compared the methods on a single price, and Monte Carlo won. A single price is rarely what is needed. If the option must be quoted and re-hedged tomorrow, next week and in many different market states, is a one-price comparison still the right one? Each new state costs Monte Carlo a fresh inner simulation, while a trained value-and-hedge solver answers with one forward pass. This section tests whether training the solver pays off in that setting, on basket calls with up to 100 assets.

Section 5.1 gives the training settings. Section 5.2 starts with a basket that has an exact solution, so that values and deltas can be checked node by node (Experiment 1). Section 5.3 moves to a basket with no closed form, where the hedge has to be judged by the risk it leaves (Experiment 2).

### 5.1 Training settings

The market and the options are those of the heterogeneous market in Section 2.1. Each solver run uses 3,000 Adam steps with batches of 512 paths, and we report the mean of two seeds.

### 5.2 Experiment 1: values and deltas at future nodes

Risk calculations such as exposure profiles, hedge simulations and margin need the option’s value and delta along many simulated scenarios. We start with a payoff that has an exact solution, the geometric basket call, so that every value and every delta can be checked directly at the node where it is computed. The 10,000 nodes are those of Section 2.1.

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

Table 5. Values and deltas at 10,000 future nodes for 50 assets. Value error is the root mean square error as a percentage of today’s exact value. Delta error is the relative root mean square error over all assets and nodes. The hedge column is the standard deviation of the hedged P&L when each method’s delta is used along the same 500 paths.

The solvers’ values and hedges are about as accurate as nested Monte Carlo with 1,000 inner paths, although their per-asset deltas are much less accurate. Most of the per-asset error offsets across assets and is diversified away in the hedge. For one MLP seed the basket-direction error is 4.6%, and weighting the error by its contribution to the hedge’s instantaneous variance gives 2.5%. The corresponding figures for nested Monte Carlo with 1,000 paths are 1.3% and 1.3%. The solver also learns the hedge on the 20-date grid itself, not the continuous-time delta. At 10 assets both solvers hedge slightly better than the exact continuous-time delta, with standard deviations of 1.589 and 1.588 against 1.592. The trained MLP costs 2.4 microseconds per node, about 140 times less than nested Monte Carlo at comparable hedge quality, after 163 seconds of training. The last two rows are an ablation with an unconstrained d-dimensional delta head. Without the basket-direction factorisation (13), the delta error at 50 assets rises to about 25% and the hedge deteriorates to 1.50.

![95% potential future exposure profile from three methods against the exact profile](figures/bsde_dynamic_pfe.png)

Figure 6. Both solvers track the exact exposure profile; nested Monte Carlo at a similar per-node cost is noisier.

Note. The 95% potential future exposure of a long position at each date across the 500 scenarios, 50 assets. Nested Monte Carlo with 100 inner paths has a similar per-node cost to the KAN.

| Assets, method | Value error | Delta error | Hedged P&L std | Std with exact delta |
| --- | --- | --- | --- | --- |
| 10, nested MC, K = 1,000 | 2.62% | 1.51% | 1.605 | 1.592 |
| 10, nested MC, K = 10,000 | 0.84% | 0.47% | 1.591 | 1.592 |
| 10, Deep BSDE + MLP | 3.09% | 3.08% | 1.589 | 1.592 |
| 10, Deep BSDE + KAN | 3.06% | 3.28% | 1.588 | 1.592 |
| 50, nested MC, K = 1,000 | 2.58% | 1.51% | 1.391 | 1.367 |
| 50, nested MC, K = 10,000 | 0.83% | 0.48% | 1.365 | 1.367 |
| 50, Deep BSDE + MLP | 3.26% | 10.75% | 1.388 | 1.367 |
| 50, Deep BSDE + KAN | 3.26% | 17.11% | 1.384 | 1.367 |
| 100, nested MC, K = 1,000 | 2.60% | 1.52% | 1.356 | 1.334 |
| 100, nested MC, K = 10,000 | 0.83% | 0.47% | 1.338 | 1.334 |
| 100, Deep BSDE + MLP | 3.16% | 14.61% | 1.340 | 1.334 |
| 100, Deep BSDE + KAN | 3.34% | 27.70% | 1.348 | 1.334 |

Table 6. The same experiment at 10, 50 and 100 assets. Value error stays near 3% for both solvers. Per-asset delta error grows with the number of assets, and the hedge stays close to the exact delta’s. Columns as in Table 5.

Note. Mean of two seeds for the solvers. The 100-asset runs were made on a different machine from the others, so their times are not reported.

The experiment is repeated at 10 and 100 assets in Table 6. The value error does not depend on the number of assets: it is 3.1–3.3% for both solvers at every size. The per-asset delta error does. It rises from 3% to 11% to 15% for the MLP and from 3% to 17% to 28% for the KAN, while nested Monte Carlo stays at 1.5% with 1,000 inner paths because each asset’s delta is estimated separately. The hedge is much less sensitive than the delta. The MLP’s hedged standard deviation is within 1.6% of the exact delta’s at every size, and the KAN’s within 1.3%, which is about what nested Monte Carlo with 1,000 inner paths achieves. Cost moves the other way. From 10 to 50 assets the per-node cost of nested Monte Carlo with 1,000 inner paths rises fourfold, from 8.5 × 10⁻⁵ to 3.4 × 10⁻⁴ seconds, and the MLP’s by less than twofold, from 1.4 × 10⁻⁶ to 2.4 × 10⁻⁶. The MLP’s cost advantage therefore grows from about 60 times to about 140 times.

### 5.3 Experiment 2: hedging an arithmetic basket without a closed form

Experiment 1 could check each value and delta against an exact answer at the same node. The payoff that actually needs a numerical method offers no such check: the arithmetic basket call has no closed-form value or delta. The evaluation therefore changes in two ways. The price today is compared with a Monte Carlo estimate from 2²² antithetic pairs, which is accurate enough to stand in for the truth. The hedge cannot be checked node by node, so it is judged by its result. We sell the option, rebalance with each method’s delta at the 20 dates along 1,000 fresh paths, and compare the standard deviation of the hedged P&L with that of nested Monte Carlo with 10,000 inner paths, the most accurate baseline, on the same paths.

| Method | Price error | Hedged P&L std | Excess std [95% CI] | Seconds per node |
| --- | --- | --- | --- | --- |
| Levy moment matching | 1.39% | 1.407 | −0.004 [−0.012, +0.004] | 4.9 × 10⁻⁶ |
| Nested MC, K = 100 | – | 1.472 | +0.060 [+0.028, +0.091] | 7.1 × 10⁻⁵ |
| Nested MC, K = 1,000 | – | 1.414 | +0.003 [−0.009, +0.014] | 6.9 × 10⁻⁴ |
| Nested MC, K = 10,000 | – | 1.412 | 0 | 6.9 × 10⁻³ |
| Deep BSDE + MLP | 0.02% | 1.427 | +0.015 [−0.007, +0.039] | 1.5 × 10⁻⁶ |
| Deep BSDE + KAN | 0.03% | 1.412 | +0.000 [−0.023, +0.024] | 3.2 × 10⁻⁵ |

Table 7. Delta hedging the heterogeneous arithmetic basket call with 50 assets. Price error is relative to a 2²² pair Monte Carlo reference. Excess standard deviation is relative to nested Monte Carlo with 10,000 inner paths, with a 95% paired-bootstrap interval.

![Hedged P&L standard deviation against total computation time](figures/bsde_hedge.png)

Figure 7. Only nested Monte Carlo with 100 inner paths is distinguishable from the best hedge.

Note. Each point is one method, 50 assets. The horizontal axis includes training time for the solvers.

Neither solver’s hedge is distinguishable from nested Monte Carlo with 10,000 inner paths, which costs 0.007 seconds per node. Levy’s approximation hedges equally well at negligible cost but misprices the option by 1.39%, about 50 times the solvers’ error. At 10 assets its price error is 1.87% and the MLP’s excess of 0.026 is marginally significant. Discrete rebalancing dominates the hedging error, so any reasonably accurate delta lands near the same floor. The two costs of the solver arise at different times. Training, about 150 seconds for the MLP, can be done before trading starts. During trading the MLP returns a delta in about 1.5 microseconds per node, about 450 times faster than nested Monte Carlo with 1,000 inner paths, which needs 14 seconds for the 20,000 nodes of this experiment.

> **What Section 5 shows.** When values and hedges are needed at many states, the solver pays off. The trained MLP is about as accurate as nested Monte Carlo with 1,000 inner paths at about 1/140 of the cost per node. Its per-asset delta errors grow with the number of assets but largely cancel in the hedge. Without a closed form it prices about 50 times more accurately than moment matching. The KAN does no better than the MLP here and costs about ten times as much to train.

## 6. Application: Prediction Markets

The last step is to put the same question to contracts that trade. A prediction-market contract pays $1 if an event happens, and when the event is a price crossing a level the contract is a digital option. We take two such contracts. They differ in the way Sections 4 and 5 differ: the first needs one price and has a closed form, and the second needs many prices and hedges and has none.

Section 6.1 prices Kalshi thresholds from listed options and asks what the volatility input contributes. Section 6.2 applies the value-and-hedge solver of Section 3.2.2 to Polymarket’s weekly ranking: it states the contract as a BSDE, sets out the model and the solver, tests them on simulated weeks (Experiment 3) and on realised weeks (Experiment 4), and ends with response time.

### 6.1 Kalshi thresholds are one-asset digitals

A Kalshi threshold has a closed-form benchmark, so the question here is not whether a solver is needed. It is how much the volatility input matters for matching the market’s midpoint. A Kalshi threshold contract pays $1 if its reference index ends above a level $K$. When the index, the time and the settlement rule match a listed option’s, its price $p(K)$ is the slope of the call price $C(K)$ in the strike ([Breeden and Litzenberger, 1978](https://doi.org/10.1086/296025)):

$$ p(K) = -\dfrac{\partial C}{\partial K} \tag{19} $$

We price it three ways. The first is Black–76 with one flat volatility σ, where *F* is the forward:

$$ p_{\mathrm{flat}}(K) = e^{-rT}\,\Phi(d_2), \qquad d_2 = \dfrac{\ln(F/K) - \sigma^2 T/2}{\sigma\sqrt{T}} \tag{20} $$

The second is a one-asset Deep BSDE network trained on the normalised flat-volatility digital, which is within 0.43¢ of (20). The third uses the smile. If implied volatility σ(K) changes with the strike, differentiating the call price as in (19) adds a term:

$$ p_{\mathrm{smile}}(K) = e^{-rT}\,\Phi(d_2) - \mathrm{Vega}(K)\,\dfrac{\partial\sigma}{\partial K} \tag{21} $$

The smile is an SVI curve ([Gatheral and Jacquier, 2014](https://arxiv.org/abs/1204.0646)) fitted to listed options of the same expiry, in total variance *w* = σ²T against log-moneyness *k* = ln(K/F):

$$ w(k) = a + b\left(\rho_s\,(k-m) + \sqrt{(k-m)^2 + s^2}\right) \tag{22} $$

Call spreads bound the digital without a model. A spread between two listed strikes, divided by their distance, pays at most the digital if both strikes are at or above *K*, and at least the digital if both are at or below it. With the spread sold at the bid for the lower bound and bought at the ask for the upper bound:

$$ \dfrac{C^{\mathrm{bid}}(K_a) - C^{\mathrm{ask}}(K_b)}{K_b - K_a} \;\leq\; p(K) \;\leq\; \dfrac{C^{\mathrm{ask}}(K_c) - C^{\mathrm{bid}}(K_d)}{K_d - K_c}, \qquad K_c < K_d \leq K \leq K_a < K_b \tag{23} $$

A Kalshi quote outside this band would be an arbitrage against listed options.

The contracts, the option quotes and the holdout dates are described in Section 2.2.

| Contract group | Quotes / dates | Black–76 | Deep BSDE | SVI smile |
| --- | --- | --- | --- | --- |
| Kalshi BTC thresholds | 27 / 3 | 2.39¢ | 2.20¢ | 2.35¢ |
| Kalshi SPX thresholds | 66 / 6 | 2.95¢ | 2.76¢ | 0.70¢ |
| Kalshi SPX ranges | 26 / 6 | 1.60¢ | 1.63¢ | 2.63¢ |

Table 8. The smile matters and the network does not. Holdout mean absolute error against Kalshi midpoints, in cents per $1.

The network reproduces Black–76, as it should, so the gain on S&P 500 thresholds comes from the second term of (21). A one-asset digital under a known volatility has a closed form, and a solver adds nothing to it. Fit to quotes is also not forecast accuracy: on S&P 500 thresholds the Brier scores are 0.354 for the smile price, 0.323 for Black–76 and 0.352 for Kalshi’s own midpoints, over six dates. All 224 S&P 500 outcomes reconcile with the official close. The median width of the band (23) is 9¢ on the S&P 500 and 100¢ on Bitcoin, where listed strikes are too far apart, and every two-sided Kalshi quote overlaps its band, so we find no model-free arbitrage. The settlement rule is a real difference: valuing the Bitcoin contracts on Deribit’s reference would flip five of the 154 payouts.

Options on single assets say nothing about how assets move together. A hypothetical $1 digital on the average BTC and ETH return above +0.20% is worth 8.26¢ at correlation −0.5 and 23.41¢ at +0.9, with the option-implied marginals fixed. Multi-asset contracts need a joint model, and that is where a high-dimensional solver belongs.

### 6.2 Weekly coin rankings: a Deep BSDE quoting and hedging engine

This is the contract that the method of Section 3 is meant for, and it is where the BSDE returns. Under a model with no drift, the price $p_j$ of the contract on coin $j$ is the probability that coin $j$ wins, and a probability that is updated as information arrives is a martingale. Each price therefore satisfies equation (2): the payoff, which is $1 if coin $j$ wins and nothing otherwise, equals today’s price plus the gains from holding the right amounts of the eight coins. The unknowns are again a price and a hedge, now eight prices and an 8 × 8 matrix of hedge ratios, and they are needed at every hour of the week and at every state the coins may reach. That is the task of the value-and-hedge solver of Section 3.2.2, with the eight prices in the place of $\hat{V}$ and the hedge matrix in the place of $\hat{\Delta}$.

The ranking contract is the opposite case to the Kalshi threshold. A market maker must update eight prices and their hedges every time the coins move, so both the speed of a quote and the quality of the hedge matter. The contract is described in Section 2.3. A market maker quoting it needs eight prices that sum to one at every hour, and how much of each coin to hold against each contract. The contract is a digital option on the argmax of eight correlated returns. It has no closed form. Its payoff is an indicator, so the pathwise Monte Carlo delta is zero on every path, and Monte Carlo must fall back on likelihood-ratio or finite-difference deltas ([Glasserman, 2003](https://doi.org/10.1007/978-0-387-21617-1)). Every new hour needs a fresh simulation.

*Model.* The state is each coin’s log return since the week opened. Coins follow correlated geometric Brownian motion with zero drift in price, so each contract’s price is a probability and a martingale. Each week is calibrated on the 26-day window of Section 2.3: historical volatilities, which range from 33% to 133% a year, and the sample correlation shrunk 25% towards the identity. Under this model a conditional Monte Carlo estimator integrates the winner’s own Gaussian shock analytically. With 20,000 draws per node it is our reference.

*Solver.* We reuse the value-and-hedge solver of Section 3.2.2, with $\hat{V}$ and $\hat{\Delta}$ replaced by the eight prices and their hedge matrix, with hourly rebalancing, 168 dates a week. The value network outputs eight logits $\ell_j$ and the prices $p_j$ are their softmax, so they are positive and sum to one by construction. The hedge network outputs an 8 × 8 matrix of dollar deltas $D_{ji}$, the notional of coin *i* to hold per $1 of contract *j*:

$$ p_j(t, x) = \dfrac{e^{\ell_j(t, x)}}{\sum_k e^{\ell_k(t, x)}}, \qquad dp_j = \sum_{i=1}^{8} D_{ji}\,\dfrac{dS^i}{S^i}, \qquad \sum_{i} D_{ji} = 0 = \sum_{j} D_{ji} \tag{24} $$

The two identities follow from the contract. A move shared by all coins does not change the ranking, and the prices always sum to one. We impose them by double-centring the network’s output. We also scale it by the natural size of a digital’s delta, $(\sigma_{\mathrm{gap}}\sqrt{T-t})^{-1}$, where $\sigma_{\mathrm{gap}}$ is a typical volatility of the gap between two coins. As in (13), the inputs use the payoff’s form but no pricing formula: the time, each coin’s return relative to the cross-sectional mean, and each coin’s gap to its best competitor, $x^i$ minus the largest other $x^k$, divided by $\sigma_{\mathrm{gap}}\sqrt{T-t}$. Each fit uses 3,000 Adam steps with batches of 256 simulated weeks. A variant takes the hedge as the gradient of the price network, D = ∂p/∂x, which satisfies (24) automatically.

*Experiment 3: a simulated week.* On the 500 simulated weeks of Section 2.3 we evaluate every method at all 84,000 hourly nodes against the reference. The hedge column sells each contract and holds the method’s deltas hourly; it reports the standard deviation of the P&L per $1 contract, averaged over the eight contracts.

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

Table 9. Pricing and hedging all eight ranking contracts at 84,000 hourly nodes. Price error is the root mean square error in cents per $1. Delta error is the relative root mean square error of the 8 × 8 dollar deltas. The interval is a paired bootstrap of the hedge’s P&L standard deviation relative to the reference delta’s.

Note. Solver rows average two seeds; their intervals are for seed 0. Training took 433 seconds for the MLP, 2,746 for the gradient variant and 5,433 for the KAN, five fits at a time with two threads each. Today’s prices from every solver are within 0.07¢ of the reference.

Hedging removes about three quarters of the P&L standard deviation of a short ranking contract. The rest comes from the jumps in a digital’s value as the leader changes between hourly rebalances. The MLP solver prices every node to within about a cent and leaves 9% more hedging risk than the reference delta. Plain Monte Carlo with 1,000 draws leaves 17% more at 80 times the MLP’s cost per node. With 10,000 draws plain Monte Carlo hedges better than the solver, at 660 times its cost per node. The gradient variant has a slightly better price, a slightly worse hedge and six times the training time. The KAN is worse on every measure and took almost thirteen times as long to train as the MLP.

*Experiment 4: eight realised weeks.* We train a solver for each of the eight settled weeks, then run it along the week’s realised hourly Binance path. Two things in this experiment come from the market and one comes from the model. The coin prices are Binance’s, and the winner of each week is the coin that Polymarket paid. The reference price along the way is not a market price. It is the conditional Monte Carlo price under our calibrated model, evaluated at the states the market actually visited. The price gap in Table 10 therefore measures how far a method is from the model’s own reference on real paths, and says nothing about Polymarket’s quotes. Those quotes cannot serve as a benchmark, for the reasons given in Section 2.3. The market enters the scores in two other ways. Each method’s hourly prices are scored against the realised winner, and its hedge is backtested on the realised path. Every contract is sold at the reference’s opening price, so the hedge is the only difference.

| Method | Price gap | Brier, every hour | Brier, 5 days left | Brier, 6 hours left | Hedged P&L [vs reference, 95% CI] |
| --- | --- | --- | --- | --- | --- |
| Uniform, 1/8 each | – | 0.875 | 0.875 | 0.875 | – |
| Current leader wins | – | 0.717 | 1.250 | 0.000 | – |
| No hedge | – | – | – | – | 31.2¢ |
| Conditional MC (reference) | – | 0.469 | 0.654 | 0.062 | 9.8¢ |
| Plain MC, likelihood ratio, 10,000 draws | 0.25¢ | 0.469 | 0.653 | 0.062 | 9.3¢ [0.90, 1.00] |
| Deep BSDE + MLP | 0.92¢ | 0.471 | 0.655 | 0.066 | 10.6¢ [0.88, 1.20] |
| Deep BSDE + KAN | 1.63¢ | 0.480 | 0.664 | 0.075 | 12.4¢ [1.11, 1.37] |

Table 10. Eight realised weeks, 64 contracts. Price gap is the root mean square gap to the reference on the realised states. The Brier score sums squared errors over the eight outcomes and averages over hours and weeks. The hedge column is the root mean square P&L per $1 contract, with a week-clustered bootstrap interval of its ratio to the reference delta’s.

Note. MLP rows average two seeds and KAN rows use one. Realised volatility exceeded the calibrated volatility in seven of the eight weeks.

On real paths the MLP solver stays within a cent of the reference and forecasts the winner as well as it does. Its hourly Brier score is 0.471 against the reference’s 0.469, and both far better than the uniform price or the current leader, except in the last hours, when the leader is almost always right. Its hedge cuts the root mean square P&L of a short contract from 31.2¢ to 10.6¢ per $1, although realised volatility exceeded the calibration in seven weeks. With eight weeks the hedge cannot be told apart from the reference delta’s. The KAN’s hedge is 26% worse than the reference’s.

![Hourly prices of two ranking contracts in the week of November 23 from the solver and the reference](figures/bsde_ranking_week.png)

Figure 8. The solver tracks the reference through a week the current leader got wrong.

Note. Week of November 23, 2026, along the realised Binance path. DOGE led for most of the week and HYPE overtook it in the final hour. Solid lines are the MLP solver, dotted lines the conditional Monte Carlo reference. Vertical lines mark five days and six hours before settlement.

![Hedged P&L of a short ranking contract under each method’s delta, simulated and realised](figures/bsde_ranking_hedge.png)

Figure 9. Every hedge removes most of the risk; the MLP comes close to the reference and the KAN trails.

Note. Left: standard deviation across 500 simulated weeks, averaged over the eight contracts (Table 9). Right: root mean square across 64 realised contracts (Table 10).

The solver turns an eight-asset digital into a quoting and hedging engine, and its two costs fall at different times. Training, 433 seconds for the MLP here, uses only data from before the week opens, so it is finished before the first quote. What matters during the week is the response time: how long a hedge request takes once the coins move.

| Method | Response time | Hedge risk vs reference |
| --- | --- | --- |
| Deep BSDE + MLP | 0.08 ms | +9% |
| Deep BSDE + KAN | 0.29 ms | +23% |
| Plain MC, likelihood ratio, 1,000 draws | 0.10 ms | +17% |
| Plain MC, likelihood ratio, 10,000 draws | 0.74 ms | +2% |
| Conditional MC, 1,000 draws | 0.67 ms | +1% |
| Conditional MC, 20,000 draws (reference) | 7.1 ms | 0 |

Table 11. Response time for one state: all eight prices and their 64 hedge ratios, on one CPU thread, median of repeated calls (`empirical_results/bsde/ranking/latency.json`). The hedge column repeats Table 9.

Plain Monte Carlo with 1,000 draws responds about as fast as the MLP but leaves twice its excess hedging risk. The Monte Carlo methods that hedge better take 8 to 85 times longer. For one state the network’s time is mostly framework overhead. In batches, for a book of positions or a set of risk scenarios, the MLP costs 1.8 microseconds per state, 80 to 660 times less than plain Monte Carlo (Table 9). Response time is paid on every rebalance, and training is paid once. Hourly hedging of one contract needs 168 hedge decisions a week, and minute-level hedging about 10,000. The faster the rebalancing and the larger the book, the larger the solver’s advantage. The solver also needs only a simulator. Under dynamics with no tractable density, the likelihood-ratio and conditional estimators are unavailable and Monte Carlo would have to difference an indicator. We did not test such dynamics.

> **What Section 6 shows.** A solver is worth using only where the contract needs one. For one-asset Kalshi thresholds the option smile sets the price and the network adds nothing. For the eight-coin ranking the MLP solver returns all eight prices and their hedges in 0.08 milliseconds, forecasts the winner as well as the reference, and cuts the hedged risk of a short contract by about two thirds over eight realised weeks.

## 7. Discussion and Conclusion

### 7.1 Findings

The findings follow the order of the experiments. The comparison of the two networks runs through all three and comes last.

#### 7.1.1 One price today (Section 4)

1. *For a single price, Monte Carlo is the better tool.* Both networks price calls and digitals on up to 100 assets within 0.4% of the reference, but Monte Carlo is one to two orders of magnitude faster (Sections 4.2 and 4.4).
2. *A right price can come with a wrong delta.* Under time-varying volatility the 100-asset delta at time 0 stays about 20% too high long after the price has converged. The cause is the volatility path, not the number of assets: the network learns the level of the control before its shape through time (Sections 4.2 and 4.5).
3. *The hedge separates the networks where the price does not.* At 2,000 steps only the KAN has corrected its delta, and it leaves less hedging error in eleven of twelve comparisons, at 1.9 to 3.5 times the training time. The MLP’s delta improved after 8,000 steps in a one-seed check (Sections 4.3 to 4.5).

#### 7.1.2 Values and hedges at many future states (Section 5)

4. *The solver pays off when values and hedges are needed at many states.* At 10,000 future nodes the trained MLP matches nested Monte Carlo with 1,000 inner paths on value and hedge at about 1/140 of the cost per node (Section 5.2).
5. *More assets raise the delta error but not the value error or the hedging risk.* From 10 to 100 assets the value error stays at 3.1–3.3%, the MLP’s per-asset delta error rises from 3% to 15%, and its hedged risk stays within 1.6% of the exact delta’s, because the errors offset across assets and discrete rebalancing dominates (Section 5.2).
6. *Without a closed form the solver prices more accurately than an approximation.* For the arithmetic basket it is about 50 times more accurate than moment matching and hedges as well as nested Monte Carlo with 10,000 inner paths (Section 5.3).

#### 7.1.3 Prediction-market contracts (Section 6)

7. *A one-asset contract does not need a solver.* For Kalshi thresholds the option smile sets the price, 0.70¢ from the midpoint against 2.95¢ with flat volatility, and the network adds nothing (Section 6.1).
8. *For the eight-coin ranking the solver works as a quoting and hedging engine.* It returns coherent prices and hedges at any hour. On simulated weeks its hedge leaves 9% more risk than the reference. On real weeks it forecasts the winner as well as the reference and cuts hedged risk by two thirds (Section 6.2).
9. *Training time and response time are different costs.* Training is done once, before the hedge is needed. During trading the trained network answers a single state 8 to 85 times faster than Monte Carlo of better hedge quality, and 80 to 660 times faster per state in batches (Section 6.2).

#### 7.1.4 The two networks (Sections 4 to 6)

10. *The KAN’s advantage is confined to time 0.* Its time-0 delta and hedging error were better in Section 4. At future nodes, in hedging and on the ranking contract it matched or trailed the MLP at about ten times the training cost.
11. *The structure of the hedge network mattered more than the choice of network.* Building the payoff into the hedge, the basket gradient in (13) and the ranking identities in (24), was needed for both. Without the basket gradient the 50-asset delta error rises to about 25% and the hedge deteriorates (Sections 5.2 and 6.2).

### 7.2 Limitations

The limitations are grouped by the section they qualify.

#### 7.2.1 Data (Section 2)

- *Simulated markets are Gaussian.* Every simulated experiment uses geometric Brownian motion, where Monte Carlo can sample exactly.
- *Market samples are small.* Three to six Kalshi holdout dates and eight ranking weeks.
- *Quotes are not fills.* Quote timestamps do not establish that both legs could be traded together, and Polymarket’s ranking books were too thin to compare quotes at all.

#### 7.2.2 Method (Section 3)

- *Linear pricing only.* The setting where the solver should gain most, a nonlinear pricing equation or dynamics without a tractable density, is untested.
- *One size per network.* Neither network was tuned, and the KAN was run in one configuration per experiment.

#### 7.2.3 One price today (Section 4)

- *Delta at time 0 only.* Later deltas are judged only through the hedging error.
- *Equal steps, not equal time.* The KAN had the same number of steps as the MLP and two to three and a half times the seconds.
- *One seed for Figures 3 to 5.* The explanation of Section 4.5 rests on one fit of each network, with networks of about 1,200 parameters.

#### 7.2.4 Values and hedges at many future states (Section 5)

- *Two seeds.* Results are means of two seeds.
- *Timing.* The solvers trained five at a time on a shared CPU while Monte Carlo ran alone, which favours Monte Carlo. The 100-asset runs were made on a different machine and are not timed.
- *The hedging experiment stops at 50 assets.* Only Experiment 1 was run at 100.

#### 7.2.5 Prediction-market contracts (Section 6)

- *Fixed weekly parameters.* Each ranking solver is trained for one week’s calibrated volatilities and correlations. Re-estimating them during the week would require retraining or a network that takes them as inputs.
- *Hourly hedging only.* Faster rebalancing raises the number of hedge requests, which favours the solver, but it also needs a finer training grid, and we did not test it.
- *The reference on real paths is a model.* The price gap on realised weeks is measured against the model’s own conditional Monte Carlo price, and the ranking contract has a tractable reference only because the dynamics are Gaussian.

### 7.3 Conclusion

Deep BSDE solvers price high-dimensional basket options accurately, but for one price at one date plain Monte Carlo is the better tool. Their value is the trained function: one network that returns a value and a hedge at any time and state for microseconds each. That replaces the nested simulations needed for exposure profiles, hedge simulations and quoting, and it prices payoffs without closed forms more accurately than standard approximations. The weekly coin ranking shows the same trade in a live market. The solver becomes a quoting and hedging engine for an eight-asset digital that Monte Carlo handles only with special estimators. It is trained before the market opens and then answers each hedge request in a fraction of a millisecond, an advantage that grows with the rebalancing frequency. The MLP was the better network for this work. The KAN’s better time-0 delta did not survive the move to future states, and it cost about ten times as much to train.

## Reproducibility and data availability

The repository contains both solvers, both networks, the Monte Carlo baselines, the market collectors, result summaries, figures and tests. Raw market records are collected locally from public endpoints. The saved aggregate results are sufficient to render this paper offline. Section 4 reruns with `python -m research.kan_delta` (results from a Colab GPU), Section 5 with `python -m research.bsde.run` jobs and `python -m research.bsde.summarize`, and Section 6.2 with `python -m research.extensions.collect_rank`, `python -m research.bsde.ranking_run` jobs and `python -m research.bsde.ranking_summary`.

## References

- [Breeden, D. T., and Litzenberger, R. H. (1978). Prices of state-contingent claims implicit in option prices. Journal of Business, 51(4), 621–651.](https://doi.org/10.1086/296025)
- [El Karoui, N., Peng, S., and Quenez, M. C. (1997). Backward stochastic differential equations in finance. Mathematical Finance, 7(1), 1–71.](https://doi.org/10.1111/1467-9965.00022)
- [Gatheral, J., and Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces. Quantitative Finance, 14(1), 59–71.](https://arxiv.org/abs/1204.0646)
- [Glasserman, P. (2003). Monte Carlo Methods in Financial Engineering. Springer.](https://doi.org/10.1007/978-0-387-21617-1)
- [Han, J., Jentzen, A., and E, W. (2018). Solving high-dimensional partial differential equations using deep learning. PNAS, 115(34), 8505–8510.](https://www.pnas.org/doi/10.1073/pnas.1718942115)
- [Handal, R., and Hirano, M. (2026). KANHedge: Efficient hedging of high-dimensional options using Kolmogorov–Arnold network-based BSDE solver. arXiv:2601.11097.](https://arxiv.org/abs/2601.11097)
- [Huré, C., Pham, H., and Warin, X. (2020). Deep backward schemes for high-dimensional nonlinear PDEs. Mathematics of Computation, 89(324), 1547–1579.](https://doi.org/10.1090/mcom/3514)
- [Levy, E. (1992). Pricing European average rate currency options. Journal of International Money and Finance, 11(5), 474–491.](https://doi.org/10.1016/0261-5606%2892%2990013-N)
- [Liu, Z., Wang, Y., Vaidya, S., et al. (2024). KAN: Kolmogorov–Arnold networks. arXiv:2404.19756.](https://arxiv.org/abs/2404.19756)
- [Pardoux, E., and Peng, S. (1990). Adapted solution of a backward stochastic differential equation. Systems & Control Letters, 14(1), 55–61.](https://doi.org/10.1016/0167-6911%2890%2990082-6)
- [Raissi, M. (2018). Forward-backward stochastic neural networks: Deep learning of high-dimensional partial differential equations. arXiv:1804.07010.](https://arxiv.org/abs/1804.07010)
- [Zhou, B. (2025). A Deep Learning Approach for Solving High-Dimensional Pricing and Risk Decision Models. SSRN working paper.](https://ssrn.com/abstract=5846680)
- [Binance public data](https://github.com/binance/binance-public-data) · [Polymarket event](https://polymarket.com/event/best-performing-coin-week-of-november-30-2026) · [Kalshi historical data](https://docs.kalshi.com/getting_started/historical_data) · [Deribit historical trades](https://docs.deribit.com/api-reference/market-data/public-get_last_trades_by_currency_and_time)
