# Reproduce the research paper

[Research paper (PDF)](report/paper.pdf) · [Markdown source](report/paper.md) · [MLP vs KAN and delta supplement](report/kan_delta.md) · [Data sources and sampling](DATA.md)

The research covers the synthetic solver benchmark, Deribit-to-Kalshi BTC pricing, the BTC–ETH dependence experiment, same-close SPXW-to-Kalshi pricing, and Polymarket’s eight-coin rankings. The experiments reuse the existing `derivkit` payoffs, calibration and replication code.

## Build the paper offline

From the repository root, use Python 3.12.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-research.txt
python -m research.paper_figures
python -m research.render_report
python -m pytest -q -m 'not network' tests research/tests
```

The paper renderer uses checked-in aggregate statistics and simulated model output. The Markdown narrative and numerical tables describe the archived run. Rebuilding figures after changing the analysis inputs may require updating the narrative and tables as well.

## Deep BSDE experiments (Section 4)

Each job writes JSON (and hedge P&L arrays) to `empirical_results/bsde/`. Jobs are independent processes, so they can run in parallel; run the Monte Carlo baselines alone for clean timings.

```sh
# Experiment 1: values and deltas at future nodes, d in 10 50, seeds 0 and 1
python -m research.bsde.run bsde-dynamic 50 mlp 0
python -m research.bsde.run bsde-dynamic 50 kan 0
python -m research.bsde.run nested 50 1000            # also 100, 10000, and "1000 stepped"
# Experiment 2: hedging the arithmetic basket, d in 10 50
python -m research.bsde.run bsde-hedge 50 mlp 0
python -m research.bsde.run hedge-baselines 50
# Tables (empirical_results/bsde/summary.md) and figures (report/figures/bsde_*.png)
python -m research.bsde.summarize
```

The ablation with an unconstrained delta head is stored in `empirical_results/bsde/ablation_free_head/`; it was produced with `Solver(..., factored=False)`.

## Recompute the results

Obtain the local source panels using [DATA.md](DATA.md). From the same environment:

```sh
# Optional CPU refit. Existing synthetic results and digital curve are included.
python -m research.synthetic
python -m research.digital_bsde

python -m research.empirical
python -m research.basket
python -m research.trade_panel
python -m research.extensions.spx
python -m research.extensions.rank
python -m research.paper_figures
python -m research.render_report
python -m pytest -q -m 'not network' tests research/tests
```

A fresh checkout runs the library and model-level tests. The data-dependent tests additionally require the local panels and their generated result CSV files. Run `python -m research.verify` with the frozen BTC inputs, or `python -m research.verify --refetched` to check the BTC data invariants on a new fetch. Archived input hashes are under [provenance](provenance/).

## Versioned outputs

- [MLP against KAN: prices, deltas and hedging error](empirical_results/kan_delta.json)
- [Deep BSDE dynamic pricing and hedging results](empirical_results/bsde/summary.md)
- [Synthetic solver statistics](empirical_results/synthetic.json) and [digital curve approximation summary](empirical_results/digital_bsde_curve_summary.json)
- [Kalshi BTC snapshot results](empirical_results/btc_summary.json) and [supplemental trade results](empirical_results/trade_based_summary.json)
- [BTC–ETH simulated dependence scenarios](empirical_results/basket_scenarios.csv)
- [Kalshi S&P 500 results](empirical_results/extensions/spx_summary.json) and [Polymarket ranking results](empirical_results/extensions/ranking_summary.json)
