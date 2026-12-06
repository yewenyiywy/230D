# Reproduce the research paper

[Research paper (PDF)](report/paper.pdf) · [Markdown source](report/paper.md) · [Data sources and sampling](DATA.md)

The research covers the MLP-against-KAN Deep BSDE benchmark with delta and hedging accuracy, Deribit-to-Kalshi BTC pricing, the BTC–ETH dependence experiment, same-close SPXW-to-Kalshi pricing, and Polymarket’s eight-coin rankings. The experiments reuse the existing `derivkit` payoffs, calibration and replication code.

## Build the paper offline

From the repository root, use Python 3.12.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-research.txt
python -m research.paper_figures
python -m research.kan_delta_figure
python -m research.render_report
python -m pytest -q -m 'not network' tests research/tests
```

The paper renderer uses checked-in aggregate statistics and simulated model output. The Markdown narrative and numerical tables describe the archived run. Rebuilding figures after changing the analysis inputs may require updating the narrative and tables as well.

## Recompute the results

Obtain the local source panels using [DATA.md](DATA.md). From the same environment:

```sh
# Optional refits. Existing results are included. The MLP-against-KAN runs used the Colab
# notebook in notebooks/ (python -m research.kan_delta --device cuda --seeds 230 ... 239).
python -m research.kan_interpret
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

- MLP against KAN, ten seeds on a GPU: [400 steps](empirical_results/kan_delta_gpu_400steps.json), [2,000 steps](empirical_results/kan_delta_gpu_2000steps.json); [three-seed CPU run](empirical_results/kan_delta.json); [interpretability diagnostics](empirical_results/kan_interpret.json)
- [Synthetic solver statistics](empirical_results/synthetic.json) and [digital curve approximation summary](empirical_results/digital_bsde_curve_summary.json)
- [Kalshi BTC snapshot results](empirical_results/btc_summary.json) and [supplemental trade results](empirical_results/trade_based_summary.json)
- [BTC–ETH simulated dependence scenarios](empirical_results/basket_scenarios.csv)
- [Kalshi S&P 500 results](empirical_results/extensions/spx_summary.json) and [Polymarket ranking results](empirical_results/extensions/ranking_summary.json)
