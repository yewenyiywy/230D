# MLP against KAN in the Deep BSDE solver, with delta accuracy

Supplement to Section 3 of the [paper](paper.md). It answers the two parts of the original
proposal that the paper does not cover: a Kolmogorov–Arnold Network (KAN) as the solver's
network, and the accuracy of the Greeks.

## Setup

Same benchmark as Section 3: calls and $1 digitals on 1, 10 and 100 assets, strike and
starting prices 100, one year, 5% rate. The solver, loss, optimiser, 400 training steps,
batch size 128 and seeds 230–232 are unchanged. Only the feature network differs:

| | MLP | KAN |
| --- | --- | --- |
| Feature network | 3 → 32 → 32, SiLU | 3 → 10 → 10, cubic B-splines on 5 intervals plus a SiLU branch per edge |
| Parameters (whole model) | 1,251 | 1,213 |

**Delta** is the sum of the per-asset deltas at time 0: the change in price when every
starting price moves by $1. The solver never outputs it directly. We read it from the learned
first-step controls in two ways: from the idiosyncratic controls, and (for correlated
baskets) from the common-factor control. A converged solver gives the same value both ways.

**Reference deltas** are closed-form in one dimension. For baskets they come from conditional
Monte Carlo (200,000 antithetic pairs): given the idiosyncratic shocks, the basket is lognormal
in the common shock, so price and delta are closed-form inside the expectation. For the
100-asset call, bump-and-revalue gives 0.7213 against 0.7211.

## Results

Mean absolute error over three seeds, as a percentage of the reference value. "Hedged sd" is
the standard deviation of the hedged terminal payoff divided by the unhedged one, on 4,096
held-out paths.

| Payoff | Assets | Network | Price error | Delta error (idiosyncratic) | Delta error (common factor) | Hedged sd | Seconds per seed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Call | 1 | MLP | 0.12% | 1.4% | – | 0.15 | 1 |
| Call | 1 | KAN | 0.13% | 0.2% | – | 0.13 | 2 |
| Call | 10 | MLP | 0.19% | 1.0% | 1.2% | 0.16 | 7 |
| Call | 10 | KAN | 0.19% | 0.4% | 1.1% | 0.15 | 18 |
| Call | 100 | MLP | 0.16% | 12.7% | 22.8% | 0.19 | 119 |
| Call | 100 | KAN | 0.14% | 13.1% | 19.8% | 0.18 | 287 |
| Digital | 1 | MLP | 0.49% | 1.7% | – | 0.53 | 1 |
| Digital | 1 | KAN | 0.70% | 4.2% | – | 0.48 | 2 |
| Digital | 10 | MLP | 0.25% | 3.5% | 1.5% | 0.59 | 5 |
| Digital | 10 | KAN | 0.25% | 3.6% | 3.5% | 0.57 | 18 |
| Digital | 100 | MLP | 0.15% | 10.7% | 24.0% | 0.60 | 105 |
| Digital | 100 | KAN | 0.14% | 9.8% | 22.3% | 0.59 | 287 |

![Price error, delta error and training time by case and network](figures/kan_delta.png)

## What the results say

1. **Prices do not separate the two networks.** Price errors are within 0.21 percentage
   points of each other in every case, and within 0.02 in five of six. With the same seed the two networks see the same
   simulated paths, and the price estimate is dominated by that sampling noise.
2. **An accurate price does not imply an accurate delta.** In the 100-asset cases the price
   is within 0.16% of the reference while the delta is 10–24% too high, in all twelve runs
   and for both networks.
3. **The delta error comes from time-varying volatility, not from dimension.** The 100-asset
   case is the only one with Zhou's sinusoidal volatility. Giving the 10-asset call the same
   volatility produces the same 20% overestimate, and a 100-asset call with constant
   volatility gives 0.68–0.73 against a reference of 0.72 (one seed each, exploratory).
   Longer training removes the bias: on the 10-asset time-varying case (seed 230, reference
   0.679) the MLP delta is 0.82 after 400 steps, 0.80 after 2,000 and 0.66 after 8,000; the
   KAN delta is 0.81, 0.67 and 0.69. The price converges long before the control does.
4. **KAN hedges slightly better and takes two to four times as long.** Its hedged standard deviation is
   lower in all six cases, by 2–12%, and its call deltas are closer in one and ten dimensions.
   Training takes 2.2–3.6 times as long at equal steps on a CPU. In the single-seed
   longer-training check the KAN delta converged in fewer steps, which more seeds would need
   to confirm.
5. **Digitals stay hard to hedge for both.** Hedging removes 81–87% of a call's standard
   deviation but only 40–52% of a digital's. The payoff jump at the strike, not the network,
   is the limit.

## Limits

- Three seeds per case, 400 training steps, one KAN configuration (grid 5, width 10). The
  KAN-against-MLP differences in items 1 and 4 are small relative to seed variation.
- Delta is checked at time 0 only. The hedged standard deviation is the only path-level
  measure.
- The longer-training and constant-volatility checks in item 3 are single-seed and are not in
  `empirical_results/kan_delta.json`.
- The KAN is not yet applied to the Kalshi comparison in Section 4. That needs the local
  market panels.

## Reproduce

```sh
python -m research.kan_delta          # about 50 minutes on 2 CPU cores
python -m research.kan_delta_figure
```

Results are in [`empirical_results/kan_delta.json`](../empirical_results/kan_delta.json).

Related work: Liu et al. (2024), [KAN: Kolmogorov–Arnold Networks](https://arxiv.org/abs/2404.19756);
Handal and Hirano (2026), [KANHedge](https://arxiv.org/abs/2601.11097), who compare KAN and MLP
networks inside a BSDE hedger for basket options.
