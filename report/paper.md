# Deep BSDE pricing with MLP and KAN networks

**Benchmarks, hedge ratios and an application to prediction-market digitals**

MFE 230D research project · Lex Qiu, Wenyi Ye, Aditya Aryan · December 2026

## Abstract

We study how a Deep BSDE solver compares with Black–Scholes and Monte Carlo when the network inside it is a multi-layer perceptron (MLP) or a Kolmogorov–Arnold network (KAN) of the same size. The test cases are calls and $1 digitals on baskets of 1, 10 and 100 assets. Both networks price every case within 0.4% of the reference, so the price does not separate them. The hedge ratio does. With time-varying volatility in 100 dimensions the delta is about 20% too high while the price is right, and with five times more training only the KAN corrects it. The KAN also leaves less hedging error in eleven of twelve comparisons, at 1.9–3.5 times the training time. Monte Carlo remains far faster than either network for these payoffs. We then price Kalshi prediction-market contracts, which are digital options, from listed options. A price that uses the volatility smile is within 0.70¢ of Kalshi's S&P 500 midpoints, and we find no model-free arbitrage.

**Keywords** · Deep BSDE, Kolmogorov–Arnold networks, hedge ratios, digital options, static replication, prediction markets

## 1. Introduction

Closed forms and Monte Carlo price most standard derivatives well. They struggle in two places. A payoff on many correlated assets has no closed form, and a grid method cannot cover a hundred dimensions. Monte Carlo still gives the price there, but it gives one number: it does not say how to hedge along the way.

The Deep BSDE solver of [Han, Jentzen and E (2018)](https://www.pnas.org/doi/10.1073/pnas.1718942115) is one answer. It writes the price as a backward stochastic differential equation and trains a neural network to be the hedge. The price and the hedging strategy come out together. The network is usually an MLP. [Liu et al. (2024)](https://arxiv.org/abs/2404.19756) proposed the KAN, which puts a learnable curve on every connection, and [Handal and Hirano (2026)](https://arxiv.org/abs/2601.11097) used one inside a BSDE hedger for basket options.

Our question is how a Deep BSDE solver with an MLP or a KAN compares with the traditional methods on four things: the accuracy of the price, the accuracy of the hedge ratio, the cost, and how all three change with the number of assets.

We answer it in two stages. The first is a controlled benchmark that follows the settings of [Zhou (2025)](https://ssrn.com/abstract=5846680). The model is known and exact references exist, so every error is numerical and the two networks can be compared like for like. The second takes the same pricing tools to real contracts: Kalshi prediction markets on Bitcoin and the S&P 500, which pay $1 if an index ends above a level. There the difficulty is different. The settlement rule is not the option's, and options on single assets say nothing about how assets move together.

Compared with the earlier work we add digital payoffs, time-varying volatility, a check of the solver's delta against a reference, and quoted contracts.

Section 2 sets out the model, the payoffs and the reference values. Section 3 describes the solver, the two networks and how we read a delta from them. Section 4 reports the benchmark. Section 5 is the application to Kalshi. Section 6 collects the findings and their limits, and Section 7 concludes.

## 2. Problem setup

### 2.1 The market model

There are *d* assets, each starting at 100. Under the pricing measure every asset grows at the rate *r* = 5% and is hit by two shocks: one common to all assets and one of its own.

$$ \dfrac{dS_t^i}{S_t^i} = r\,dt + \sigma(t)\left(\sqrt{\rho}\,dW_t^0 + \sqrt{1-\rho}\,dW_t^i\right), \quad i = 1,\ldots,d \tag{1} $$

The Brownian motions *W*⁰, …, *W*ᵈ are independent, so any two assets have correlation ρ. Volatility σ(t) depends on time only.

### 2.2 Payoffs and cases

Both payoffs depend on the average price at expiry *T* = 1, with strike *K* = 100. The call pays the excess over the strike, and the digital pays $1 if the average ends above it.

$$ g_{\mathrm{call}} = \left(\bar{S}_T - K\right)^{+}, \qquad g_{\mathrm{digital}} = \mathbf{1}\{\bar{S}_T > K\}, \qquad \bar{S}_T = \dfrac{1}{d}\sum_{i=1}^{d} S_T^i \tag{2} $$

The price today is the discounted expected payoff, *V*₀ = e⁻ʳᵀ E[g]. Table 1 lists the three cases, taken from Zhou (2025).

Table 1. The three benchmark cases. Each is run with a call and with a digital.

| Assets | Correlation ρ | Volatility σ(t) | Time steps | Reference price |
| --- | --- | --- | --- | --- |
| 1 | none | 0.20 | 40 | Black–Scholes |
| 10 | 0.3 | 0.20 | 50 | Monte Carlo |
| 100 | 0.2 | 0.20 + 0.05 sin(2πt) | 50 | Monte Carlo |

### 2.3 Reference prices and deltas

In one dimension the price and the delta are the Black–Scholes formulas. For baskets the reference price is Monte Carlo with 500,000 antithetic pairs, sampling the terminal prices exactly.

By *delta* we mean the sum of the per-asset deltas, Δ = Σᵢ ∂V/∂Sⁱ: the change in price when every asset rises by $1. A basket has no closed form for it, but conditioning helps. Fix each asset's own shocks εᵢ. What is left is a single lognormal variable in the common shock ξ⁰:

$$ \bar{S}_T = 100\,A\,e^{s\,\xi^0}, \qquad A = \dfrac{1}{d}\sum_{i=1}^{d}\exp\left(r - \dfrac{v}{2} + \sqrt{v(1-\rho)}\,\varepsilon_i\right), \qquad s = \sqrt{v\rho}, \qquad v = \int_0^1 \sigma^2(t)\,dt \tag{3} $$

Given *A*, the delta is a Black–Scholes expression. We average it over 200,000 draws of the εᵢ:

$$ \Delta_{\mathrm{call}} = e^{-r}\,\mathbb{E}\left[A\,e^{s^2/2}\,\Phi(m+s)\right], \qquad \Delta_{\mathrm{digital}} = e^{-r}\,\mathbb{E}\left[\dfrac{\varphi(m)}{100\,s}\right], \qquad m = \dfrac{\ln A}{s} \tag{4} $$

Here Φ and φ are the standard normal distribution and density. For the 100-asset call this gives 0.7211. Bumping every price and repricing gives 0.7213.

## 3. Method

### 3.1 From a price to a BSDE

Let *V*(t, S) be the price at time *t*. The discounted price e⁻ʳᵗ *V* is a martingale, and a martingale driven by Brownian motions is a sum of stochastic integrals against them. Writing this out at expiry gives the equation the solver works with:

$$ e^{-rT} g(S_T) = V_0 + \sum_{j=0}^{d}\int_0^T Z_t^j\,dW_t^j \tag{5} $$

Itô's formula says what the integrands are. Each is a delta, scaled by price and volatility:

$$ Z_t^i = e^{-rt}\,\sigma(t)\sqrt{1-\rho}\;S_t^i\,\dfrac{\partial V}{\partial S^i}, \qquad Z_t^0 = e^{-rt}\,\sigma(t)\sqrt{\rho}\,\sum_{i=1}^{d} S_t^i\,\dfrac{\partial V}{\partial S^i} \tag{6} $$

Equation (5) reads as a hedging statement. Start with *V*₀ in cash, hold the positions in (6), and the account ends at the payoff on every path. So if we can find a number *V*₀ and functions *Z* that make (5) hold, we have the price and the hedge at once.

### 3.2 The Deep BSDE solver

The solver makes *V*₀ a trainable number *y*₀ and *Z* a neural network, and searches for the pair that makes (5) hold on simulated paths.

Time is cut into *N* steps of length Δt = 1/N. With xⁱ = ln(Sⁱ/100) and standard normal draws ξ, the model (1) is simulated exactly:

$$ x_{k+1}^i = x_k^i + r\,\Delta t - \dfrac{v_k}{2} + \sqrt{v_k}\left(\sqrt{\rho}\,\xi_k^0 + \sqrt{1-\rho}\,\xi_k^i\right), \qquad v_k = \int_{t_k}^{t_{k+1}} \sigma^2(u)\,du \tag{7} $$

One network *f* is shared by all assets. For asset *i* at step *k* it sees the asset's own log price, the average log price and the time, and returns a vector of features. Two linear read-outs turn the features into controls: *a* for each asset's own shock and *c* for the common shock.

$$ h_k^i = f_\theta\left(x_k^i,\; \bar{x}_k,\; t_k\right), \qquad a_k^i = \dfrac{1}{d}\left(w_a \cdot h_k^i + b_a\right), \qquad c_k = w_c \cdot \bar{h}_k + b_c \tag{8} $$

Sharing the network is what lets the same 1,200 parameters serve 1 asset or 100: the assets are interchangeable, so one rule fits them all. The controls stand in for *Z* in (5), and the integral becomes a sum:

$$ I_\theta = \dfrac{1}{\sqrt{N}}\sum_{k=0}^{N-1}\left(c_k\,\xi_k^0 + \sum_{i=1}^{d} a_k^i\,\xi_k^i\right) \tag{9} $$

Training minimises the squared gap between the two sides of (5):

$$ L(y_0, \theta) = \mathbb{E}\left[\left(y_0 + I_\theta - e^{-rT} g(S_T)\right)^2\right] \tag{10} $$

The loss is zero only when *y*₀ is the price and the controls are the true integrands. The only training signal is the simulated payoff; no price or delta is ever shown to the network. Algorithm 1 gives the full procedure.

Algorithm 1. Deep BSDE training, for either network.

```
Input    payoff g, time steps N, batch size M = 128, network f (MLP or KAN), training steps J
Start    y0 ← average of e^(−rT)·g over one simulated batch;  θ ← random
for j = 1 … J:
    draw ξ0[k] and ξ[i,k] ~ N(0,1) for every step k, asset i and path
    x[i] ← 0 for every asset;   I ← 0
    for k = 0 … N−1:
        h[i] ← f(x[i], mean(x), t_k)                  same network for every asset
        a[i] ← (w_a·h[i] + b_a) / d                   control on asset i's own shock
        c    ← w_c·mean(h) + b_c                      control on the common shock
        I    ← I + (c·ξ0[k] + Σ_i a[i]·ξ[i,k]) / √N   running hedge gain, equation (9)
        x[i] ← x[i] + r·Δt − v_k/2 + √v_k·(√ρ·ξ0[k] + √(1−ρ)·ξ[i,k])        equation (7)
    loss ← average over the M paths of (y0 + I − e^(−rT)·g)²                 equation (10)
    update (y0, θ) with one Adam step; learning rate 0.003 falling to 0.0003 on a cosine curve
Return   the price y0 and the controls a, c at every step
```

Two details matter in practice. Call payoffs are divided by 10 during training so that calls and digitals have losses of similar size. And *y*₀ starts at a Monte Carlo average of one batch, so the first steps are spent on the hedge and not on finding the level of the price. The formulas in this section are written without the scaling.

### 3.3 Two networks: MLP and KAN

The two networks differ only in *f*. The input is *u* = (xⁱ, x̄, t).

The MLP has two hidden layers of width 32. Each layer mixes its inputs with a weight matrix and then applies one fixed curve, SiLU, to every unit:

$$ f_{\mathrm{MLP}}(u) = \mathrm{silu}\left(W_2\,\mathrm{silu}\left(W_1 u + b_1\right) + b_2\right), \qquad \mathrm{silu}(z) = \dfrac{z}{1+e^{-z}} \tag{11} $$

The KAN has two layers of width 10 and works the other way round. Every connection from input *p* to output *q* has its own learnable curve, and an output is the sum of the curves that arrive at it:

$$ y_q = b_q + \sum_{p}\phi_{qp}(u_p), \qquad \phi_{qp}(u) = w_{qp}\,\mathrm{silu}(u) + \sum_{m=1}^{8} c_{qpm}\,B_m(u) \tag{12} $$

The *B*ₘ are cubic B-splines on five equal intervals of [−2, 2], which makes eight basis functions per connection. In the MLP what is learned is how to mix the inputs. In the KAN what is learned is the shape of each curve, and a curve can be plotted.

The widths are chosen so that the sizes match: 1,251 parameters for the MLP and 1,213 for the KAN. Loss, optimiser, batch size and seeds are the same. Each network is trained for 400 steps and again for 2,000, with ten seeds.

### 3.4 Reading the delta from the solver

The solver returns controls, not deltas. Equation (6) converts one into the other. At step *k*, with every asset at the same price *S* and σₖ the volatility over the step, the controls on the assets' own shocks give

$$ \Delta_k = \dfrac{e^{r t_k}}{S\,\sigma_k\sqrt{1-\rho}}\sum_{i=1}^{d} a_k^i, \qquad \sigma_k = \sqrt{v_k / \Delta t} \tag{13} $$

and the control on the common shock gives a second estimate of the same number:

$$ \Delta_k = \dfrac{e^{r t_k}}{S\,\sigma_k\sqrt{\rho}}\;c_k \tag{14} $$

We report (13) for one asset, where there is no common shock, and (14) for baskets. All deltas in Section 4 are at time 0.

### 3.5 How we compare

Every fit is measured in the same way, as listed in Table 2. The hedging error needs a formula. On 4,096 new paths we hold the learned hedge and compare the risk left with the risk of doing nothing:

$$ \mathrm{hedging\ error} = \dfrac{\mathrm{sd}\left(e^{-rT} g(S_T) - I_\theta\right)}{\mathrm{sd}\left(e^{-rT} g(S_T)\right)} \tag{15} $$

A perfect hedge scores 0 and no hedge scores 1.

Table 2. What we report for every fit, and why.

| Measure | Definition and purpose |
| --- | --- |
| Price error | Absolute gap between *y*₀ and the reference price, as a percentage of the reference, averaged over ten seeds. |
| Delta error | The same gap for the delta at time 0. A solver can price well and hedge badly, so we check both. |
| Hedging error | Equation (15). It judges the hedge along whole paths. Lower is better. |
| Training time | Seconds for one fit on the same GPU. |
| Paired test | Wilcoxon signed-rank test across the ten seeds. With the same seed both networks train on the same paths, so the test compares the networks and not the paths. |

## 4. Benchmark results

### 4.1 The price does not separate the networks

Table 3. Every price error is below 0.4%. Mean absolute error across ten seeds, as a percentage of the reference.

| Payoff, assets | Reference | MLP, 400 steps | KAN, 400 steps | MLP, 2,000 steps | KAN, 2,000 steps |
| --- | --- | --- | --- | --- | --- |
| Call, 1 | 10.4506 | 0.11% | 0.12% | 0.13% | 0.11% |
| Call, 10 | 7.5723 | 0.14% | 0.12% | 0.12% | 0.08% |
| Call, 100 | 6.5559 | 0.11% | 0.11% | 0.17% | 0.12% |
| Digital, 1 | 0.5323 | 0.24% | 0.19% | 0.15% | 0.11% |
| Digital, 10 | 0.6057 | 0.29% | 0.26% | 0.22% | 0.23% |
| Digital, 100 | 0.6555 | 0.35% | 0.34% | 0.18% | 0.20% |

The errors do not grow with the number of assets. The paired test finds no difference between the networks in ten of the twelve cells (p > 0.05). In the other two the KAN is ahead by 0.03–0.04 percentage points. With the same seed both networks see the same simulated paths, and the noise in those paths is most of the price error.

### 4.2 A right price can come with a wrong delta

Table 4. In the 100-asset cases the delta is off by about 20% until the KAN is trained longer. Mean absolute delta error at time 0 across ten seeds, as a percentage of the reference delta.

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

### 4.3 The KAN leaves less hedging error

Delta error looks at one moment. Hedging error follows the controls along whole paths. On that measure the KAN is lower than the MLP in eleven of twelve comparisons, each time significantly (p < 0.05). The twelfth, the ten-asset digital at 2,000 steps, is a tie at 0.45. At 2,000 steps the KAN's hedging error is 25% lower for the ten-asset call and 34% lower for the 100-asset call.

Figure 1. The KAN's hedge leaves less risk than the MLP's in eleven of twelve comparisons.

![Delta error and hedging error by case, network and training length](figures/kan_delta.png)

Note. Left: delta error from Table 4. Right: hedging error, equation (15), on 4,096 held-out paths. Ten seeds, Colab GPU. Sources: `empirical_results/kan_delta_gpu_400steps.json`, `kan_delta_gpu_2000steps.json`.

Digitals are hard for both networks. Hedging removes 81–91% of a call's standard deviation and 41–63% of a digital's, because the digital payoff jumps at the strike.

### 4.4 Monte Carlo is faster for these payoffs

Training time grows with the number of assets. On a GPU a 2,000-step fit takes the MLP 5 to 29 seconds and the KAN 10 to 98. At equal steps the KAN is 1.9–3.5 times slower. We did not run the comparison at equal time. In a check with one seed, the MLP's ten-asset delta under time-varying volatility did converge, after 8,000 steps.

Direct simulation beats both. On one CPU the 100-asset digital took 106 seconds to fit and 1.3 seconds to price by Monte Carlo. A European payoff under known dynamics is a plain expectation, and that is the case Monte Carlo handles best. What the solver adds is the hedge along every path. Its natural use is a nonlinear problem, where the price is no longer an expectation.

### 4.5 Why the delta can be wrong when the price is right

The controls are functions we can plot, so we asked three questions of them. Figure 2 shows the answers for one seed.

Figure 2. Both networks learn the shape of delta. After short training the delta is too high when volatility is low and too low when it is high.

![Learned delta against spot, KAN edge functions, and delta through time](figures/kan_interpret.png)

Note. Top: one-asset delta against the spot price at two dates, with the exact Black–Scholes delta, and the KAN's first-layer curves of the price. Bottom: at-the-money delta through time for a ten-asset call with the 100-asset case's volatility path, after 400 and 8,000 steps. One seed. Source: `empirical_results/kan_interpret.json`.

*Does the learned delta have the right shape?* In one dimension, yes for the call. The digital's delta is a bump at the strike that narrows towards expiry. At t = 0.9 the exact peak is 0.063. The KAN reaches 0.056 and the MLP 0.044. Over spot prices from 85 to 120 the KAN's error is about a third of the MLP's. Far from the strike, where few training paths go, the KAN is the rougher of the two.

*Where in time does the error sit?* We gave a ten-asset call the volatility path of the 100-asset case. After 400 steps the learned delta is too high where volatility is low and too low where it is high, for both networks. Equation (13) shows why this can happen: the delta is the control divided by σₖ, so a control that is right on average but has not yet learned how volatility moves through the year gives a delta that is wrong at each date. The price escapes because it depends on the total variance *v* over the year and not on when the variance arrives. Table 4 points the same way: ten assets with constant volatility have call deltas within 1%. The cause is the volatility path, not the number of assets.

*What does a KAN connection show?* Each φ in equation (12) is a curve of one variable and can be drawn. The first-layer curves of the price are smooth and close to straight lines, so the curvature of delta is built in the second layer. The plots show where the network spends its capacity. They do not give a formula for the hedge.

## 5. Application: Kalshi digitals priced from listed options

### 5.1 A threshold contract is a digital option

A Kalshi threshold contract pays $1 if its reference index ends above a level *K*. When the index, the time and the settlement rule match those of a listed option, this is the digital of equation (2) on one asset. Its price is the slope of the call price *C*(K) in the strike ([Breeden and Litzenberger, 1978](https://doi.org/10.1086/296025)):

$$ D(K) = -\dfrac{\partial C}{\partial K} \tag{16} $$

We price it three ways. The first is Black–76 with one volatility σ for all strikes, where *F* is the forward:

$$ D_{\mathrm{flat}}(K) = e^{-rT}\,\Phi(d_2), \qquad d_2 = \dfrac{\ln(F/K) - \sigma^2 T/2}{\sigma\sqrt{T}} \tag{17} $$

The second is the Deep BSDE solver of Section 3 with an MLP, trained once on the normalised one-asset digital. It is within 0.43¢ of (17) and is included to see what the network adds on real quotes.

The third uses the volatility smile. If implied volatility σ(K) changes with the strike, differentiating the call price as in (16) adds a term:

$$ D_{\mathrm{smile}}(K) = e^{-rT}\,\Phi(d_2) - \mathrm{Vega}(K)\,\dfrac{\partial\sigma}{\partial K} \tag{18} $$

The smile itself is an SVI curve ([Gatheral and Jacquier, 2014](https://arxiv.org/abs/1204.0646)) fitted to listed options of the same expiry, in total variance *w* = σ²T against log-moneyness *k* = ln(K/F):

$$ w(k) = a + b\left(\rho_s\,(k-m) + \sqrt{(k-m)^2 + s^2}\right) \tag{19} $$

A range contract, which pays if the index ends between two levels, is the difference of two thresholds.

Call spreads give a band that needs no model. A spread between two listed strikes, divided by their distance, pays at most the digital if both strikes are at or above *K*, and at least the digital if both are at or below it. With the spread sold at the bid for the lower bound and bought at the ask for the upper bound:

$$ \dfrac{C^{\mathrm{bid}}(K_a) - C^{\mathrm{ask}}(K_b)}{K_b - K_a} \;\leq\; D(K) \;\leq\; \dfrac{C^{\mathrm{ask}}(K_c) - C^{\mathrm{bid}}(K_d)}{K_d - K_c}, \qquad K_c < K_d \leq K \leq K_a < K_b \tag{20} $$

A Kalshi quote outside this band would be an arbitrage against listed options.

### 5.2 Data

For BTC we use Deribit option snapshots taken just before 07:30 UTC for the 08:00 UTC expiry. Kalshi settles on a 60-second mean of BRTI, and Deribit on a 30-minute average of its own index ([Kalshi crypto settlements](https://help.kalshi.com/en/articles/13823838-crypto-markets)). For the S&P 500 we match PM-settled SPXW chains from a public [SPX archive](https://github.com/navnoorthapar/vol-system-dashboard/tree/52cffed502939ec22099d2f9eb00a226773ccd72/data_store/options/cboe) to Kalshi contracts on the same close, with the forward from put–call parity ([Cboe contract terms](https://www.cboe.com/tradable-products/sp-500/spx-options/spx-specifications/)). Kalshi quotes are never used in calibration. The sample is 154 BTC thresholds and 224 S&P 500 contracts. The BTC holdout starts on September 1, 2026 and the SPX holdout on November 9.

### 5.3 The smile matters; the network does not

Table 5. The smile cuts the error on S&P 500 thresholds from about 3¢ to 0.70¢. Holdout mean absolute error against Kalshi midpoints, in cents per $1.

| Contract group | Quotes / dates | Black–76 | Deep BSDE | SVI |
| --- | --- | --- | --- | --- |
| Kalshi BTC thresholds | 27 / 3 | 2.39¢ | 2.20¢ | 2.35¢ |
| Kalshi SPX thresholds | 66 / 6 | 2.95¢ | 2.76¢ | 0.70¢ |
| Kalshi SPX ranges | 26 / 6 | 1.60¢ | 1.63¢ | 2.63¢ |

Figure 3. The Deep BSDE curve gives the same errors as flat-volatility Black–76, which is the model it was trained on.

![Holdout midpoint errors by model and prediction-market contract group](figures/market_quote_errors.png)

Note. Holdout mean absolute error against Kalshi midpoints by contract group and model, from Table 5.

The solver reproduces Black–76, as it should, so the gain on S&P 500 thresholds comes from the second term of (18). The smile does not help on ranges or on BTC. Fit to quotes is also not forecast accuracy. On SPX thresholds the Brier scores are 0.354 for the smile price, 0.323 for Black–76 and 0.352 for Kalshi's own midpoints, over six dates.

All 224 SPX outcomes agree with the official close. The median width of the band (20) is 9¢ on SPX and 100¢ on BTC, where listed strikes are too far apart to bound a threshold. Across 176 SPX and 85 BTC two-sided quotes, every Kalshi bid/ask overlaps its band, so we see no model-free arbitrage. The settlement rule is a real difference: valuing the BTC contracts on Deribit's reference would flip five of the 154 payouts.

### 5.4 What options do not reveal: dependence

A digital on several assets needs their joint distribution, and options on single assets give only each asset's own. We took a lognormal distribution for BTC and for ETH from their options and joined them with a Gaussian copula:

$$ S_T^j = F_j\exp\left(-\dfrac{\sigma_j^2 T}{2} + \sigma_j\sqrt{T}\,z_j\right), \quad j = 1, 2, \qquad \mathrm{corr}(z_1, z_2) = \rho \tag{21} $$

Options fix *F* and σ for each asset. Nothing fixes ρ. A hypothetical $1 digital that pays if the average return of the two is above +0.20% is worth 8.26¢ at ρ = −0.50 and 23.41¢ at ρ = +0.90, almost three times as much. At a threshold of zero the same digital moves only from 47.82¢ to 48.78¢. A digital that needs both assets to rise ranges from 15.53¢ to 41.66¢.

Figure 4. How much the assumed correlation matters depends on the threshold.

![BTC–ETH digital value against assumed correlation for three thresholds](figures/basket_dependence.png)

Note. Value of a $1 BTC–ETH digital against the assumed correlation ρ in (21), for three thresholds. The marginals stay fixed.

We also priced seven settled Polymarket weekly rankings of eight coins by simulating joint returns. In the four holdout weeks the model and a rule that picks the current leader both chose 0 of 4 winners five days out and 4 of 4 six hours out. The model added nothing we could measure. Thin trading left six usable price comparisons.

## 6. Discussion

### 6.1 Summary of findings

1. *The price does not separate the networks.* Every price error is below 0.4%, and none grows with the number of assets (Section 4.1).
2. *A right price can come with a wrong delta.* In the 100-asset cases both networks overstate delta by about 20% after 400 steps, in every seed (Section 4.2).
3. *The KAN learns the hedge in fewer steps.* After 2,000 steps its delta error is 2–5%. The MLP's is still near 20% (Section 4.2).
4. *The KAN hedges better and costs more.* It leaves less hedging error in eleven of twelve comparisons and takes 1.9–3.5 times as long to train (Sections 4.3 and 4.4).
5. *Monte Carlo is faster for these payoffs.* It prices the 100-asset digital in 1.3 seconds; the solver needs 106 (Section 4.4).
6. *Time-varying volatility causes the delta error.* Ten assets with the same volatility path show the same error, and ten assets with constant volatility do not (Section 4.5).
7. *On Kalshi contracts the smile matters and the network does not.* The smile price is within 0.70¢ of S&P 500 threshold midpoints; flat volatility is 2.95¢ away (Section 5.3).
8. *We see no model-free arbitrage.* Every two-sided Kalshi quote overlaps the band set by listed call spreads (Section 5.3).
9. *Options do not price dependence.* The same BTC–ETH digital is worth 8¢ or 23¢ depending on the correlation we assume (Section 5.4).

### 6.2 Limitations

- *Equal steps, not equal time.* The KAN had the same number of steps as the MLP and two to three and a half times the seconds. With 8,000 steps the MLP's delta also converged in our one check.
- *One KAN configuration.* Width 10 and five spline intervals. We did not tune either network.
- *Delta at time 0 only.* Later deltas are judged only through the hedging error.
- *One seed for the plots.* Section 4.5 describes one fit of each network.
- *Linear problems.* A European payoff under known dynamics favours Monte Carlo. The benchmark does not test the solver where it has no simple competitor.
- *Small market holdouts.* Three to six dates. Option timestamps do not prove that both legs could be traded together, so the arbitrage check is on quotes and not on fills.
- *The KAN has not been applied to the Kalshi panels.* Section 5 uses the MLP solver.

### 6.3 Future work

In order of what we think they are worth:

1. *Compare at equal time.* Give the MLP the KAN's seconds and see whether the gap in delta and hedging error remains.
2. *A nonlinear case.* Different borrowing and lending rates add a nonlinear term to equation (5). That is the test of whether the solver earns its training time.
3. *Deltas along the path.* Check equations (13) and (14) against the reference at several dates.
4. *The KAN on market data.* Run the KAN solver on the Kalshi panels and add executable quotes for both legs.

## 7. Conclusion

Inside a Deep BSDE solver, an MLP and a KAN of the same size give the same prices, within 0.4% of Black–Scholes and Monte Carlo for up to 100 assets. They do not give the same hedge. When volatility changes through time the price converges long before the delta, and the KAN reaches an accurate delta in fewer training steps and leaves less hedging error, at about two to three times the training time. For a European payoff neither network is worth its cost against Monte Carlo if only the price is wanted. On Kalshi contracts the choice of network is beside the point: what moves the price is the volatility smile, the settlement rule and, for several assets, a correlation that options do not reveal.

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
