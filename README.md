# derivkit: replication-based derivatives pricing and trading

MFE 230D project · Lex Qiu · Wenyi Ye · Aditya Aryan

**Research project:** [Paper](report/paper.pdf), [results and reproduction instructions](PROJECT.md).

We price a contract quoted on one venue from the portfolio of listed options that
replicates it, and trade only when the quote is outside cost-adjusted bounds, holding
the hedge. The first test case is Kalshi's daily S&P 500 and BTC contracts (cash-or-nothing
digitals) against SPXW and Deribit options. The code itself is venue- and asset-agnostic.

## How it is organised

```
adapters  ->  standard tables  ->  calibrate  ->  price  ->  replicate  ->  strategy  ->  backtest  ->  evaluate
(venue-specific)                   (everything from here on is the same for every venue)
```

Only `adapters/` and the YAML files in `configs/pairs/` know which venue or asset class is
in use. Moving to a new venue means writing one adapter that passes
`tests/test_adapters.py::test_contract`, plus one pair config.

| Package | What it does | Status |
| --- | --- | --- |
| `core` | `Instrument`, typed payoffs (vanilla, digital, range, spread), settlement rules, the seven standard table schemas and their validator | done |
| `adapters` | Kalshi, Deribit, OptionMetrics (WRDS export, with roots and XSP scaled to S&P points), CSV; network fetchers plus pure `normalize` | done (live fetchers untested in CI) |
| `calibrate` | Raw SVI fit per expiry, with Gatheral's butterfly check | done |
| `price` | Black-76 prices and Greeks, implied vol, smile-consistent digital | done |
| `replicate` | Model-free digital/range bounds from call spreads; general super/sub-replication LP | done |
| `costs` | Kalshi fee formula by date; Deribit and per-contract fee models | done (Deribit parameters to verify) |
| `strategy` | Two-tier entry rule: outside bounds (tier 1) or beyond model fair value (tier 2) | done |
| `config` | Pair config schema and loader | done |
| `market` | Forward and discount factor from put-call parity; SVI on out-of-the-money mids with a positive bid | done |
| `hedge` | Static hedges (the bounding spread for tier 1, the strikes either side for tier 2) and a dynamic delta hedge in the forward with trading costs | done |
| `backtest` | Event-driven engine, hold to expiry, exact P&L attribution (edge, fees, hedge spread, commissions, pin, basis) | done |
| `evaluate` | Net P&L, hit rate, Sharpe, drawdown, block bootstrap by settlement date, walk-forward folds and a locked holdout; settlement-basis estimate from matched settlements | done |
| `cli` | `derivkit backtest CONFIG --data DIR` (development period by default; `--open-holdout` once at the end) | done |
| Monte Carlo, PDE, Deep BSDE engines | Pricing for path-dependent and multi-asset payoffs | later |

## Getting started

```bash
uv sync                  # Python 3.11+
uv run pytest            # all tests, no network
uv run ruff check . && uv run ruff format --check . && uv run pyright
```

Pricing a Kalshi-style digital and bounding it with listed calls:

```python
import numpy as np
from derivkit.calibrate import fit_svi
from derivkit.price import implied_vol, svi_digital
from derivkit.replicate import OptionChain, digital_above_bounds

# chain: one expiry's call quotes (per unit of underlying), forward F, time t, discount df
iv = implied_vol((chain.call_bid + chain.call_ask) / 2, F, chain.strikes, t, df)
ok = np.isfinite(iv)
svi = fit_svi(np.log(chain.strikes[ok] / F), iv[ok], t)

fair = svi_digital(7399.9999, F, svi, df)  # "7,400 or above"
bounds = digital_above_bounds(chain, 7399.9999, tick=0.01)  # S&P prints to the cent
print(bounds.lower.value, fair, bounds.upper.value)
```

## Running a backtest

Put standard-table CSVs for both legs (`instruments.csv`, `quotes.csv`, `settlements.csv`)
in one folder, then:

```bash
uv run derivkit backtest configs/pairs/spx_daily_digitals.yaml --data data/spx --out results/spx
```

This writes `trades_development.csv` and `summary_development.json`. Every trade's P&L
splits exactly into

| Part | Meaning |
| --- | --- |
| `edge` | fair value minus entry price (signed) |
| `target_fee` | target venue fee |
| `hedge_spread` | cost of crossing the hedge's bid/ask |
| `hedge_fees` | option commissions |
| `pin` | hedged book's payoff at the target's settlement price minus its entry value |
| `basis` | hedge settled on a different price than the target |

The last 20% of decision dates are a holdout that runs only with `--open-holdout`.

### Static vs delta hedge

`--hedge delta` replaces the option spread with the underlying forward (futures or
perpetuals), rebalanced at every later observation: chain snapshots for the same expiry
plus any rows in `underlyings.csv`. Delta comes from the entry smile held fixed in
log-moneyness. Delta mode trades tier 2 only, because the model-free bounds hold only for a
static replicating portfolio.

A digital's delta blows up near the strike close to expiry, so discrete rebalancing leaves
large errors. In a Monte Carlo test of an at-the-money 30-day digital, the delta-hedged P&L
still has 41% of the unhedged standard deviation with 10 rebalances and 17% with 500. On the
synthetic market, the static hedge never lost on a trade, while the delta hedge's worst
trade lost 0.43 per contract. That is why the static spread is the default.

### Settlement basis

`basis_price` (underlying price units) is the allowance for the target and hedge settling on
different prices; each trade's buffer is `basis_price` times the hedge's largest payoff
slope (1 / spread width, or |delta|). With `basis_price: measured` (the BTC config), the CLI
estimates it as the 95th percentile of |S_target - S_hedge| over expiries settled before the
evaluated period; `--basis-price` overrides it.

## Conventions

* Timestamps are timezone-aware UTC; prices are USD per contract; strikes are in
  underlying units. Option chains passed to `replicate` are per unit of underlying
  (divide by the multiplier).
* Raw API responses are stored unchanged; adapters only normalise.
* Data, MLflow runs and secrets never go in git (see `.gitignore`).

## CI

`.github/workflows/ci.yml` runs lint, format check, type check and the test suite on every
pull request. Tests use the synthetic fixtures in `tests/fixtures/`; tests that call live
APIs are marked `network` and skipped in CI.
