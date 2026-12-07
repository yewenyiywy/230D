"""Tables and figures for the static and dynamic Deep BSDE experiments."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .run import OUT

FIGURES = Path("report/figures")
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
LABEL = {"mlp": "Deep BSDE + MLP", "kan": "Deep BSDE + KAN"}
ABLATION = OUT / "ablation_free_head"  # same runs with an unconstrained d-dimensional delta head
FREE = " (free Δ head)"


def load(pattern, folder=OUT):
    return [json.loads(p.read_text()) for p in sorted(folder.glob(pattern))]


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


# ---- Experiment 1 -------------------------------------------------------------------------


def static_table():
    rows = []
    for mc in load("mc_static_d*.json"):
        d, ref = mc["dimension"], mc["reference"]
        row = {"d": d, "ref_price": ref["price"], "ref_se": ref["price_se"],
               "ref_delta": ref["delta"]}
        for pairs in sorted({r["pairs"] for r in mc["runs"]}):
            runs = [r for r in mc["runs"] if r["pairs"] == pairs]
            row[f"mc{pairs}_err"] = float(np.mean([abs(r["price"] - ref["price"]) for r in runs]))
            row[f"mc{pairs}_delta_err"] = float(
                np.mean([abs(r["delta"] - ref["delta"]) / ref["delta"] for r in runs])
            )
            row[f"mc{pairs}_sec"] = float(np.mean([r["seconds"] for r in runs]))
        for kind in ("mlp", "kan"):
            fits = load(f"bsde_static_d{d}_{kind}_s*.json")
            if not fits:
                continue
            row[f"{kind}_err"] = float(np.mean([abs(f["price"] - ref["price"]) for f in fits]))
            row[f"{kind}_delta_err"] = float(
                np.mean([abs(f["delta"] - ref["delta"]) / ref["delta"] for f in fits])
            )
            row[f"{kind}_sec"] = float(np.mean([f["fit_seconds"] for f in fits]))
            row[f"{kind}_params"] = fits[0]["parameters"]
            row[f"{kind}_seeds"] = len(fits)
        rows.append(row)
    return sorted(rows, key=lambda r: r["d"])


def static_figure(rows, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.2, 3.4))
    d = [r["d"] for r in rows]
    series = [
        ("MC, 10⁵ paths", "mc100000", BLUE, "o"),
        (LABEL["mlp"], "mlp", ORANGE, "s"),
        (LABEL["kan"], "kan", AQUA, "D"),
    ]
    nudge = {"mlp": -6, "kan": 6}
    for name, key, color, marker in series:
        err = [100 * r.get(f"{key}_err", np.nan) / r["ref_price"] for r in rows]
        sec = [r.get(f"{key}_sec", np.nan) for r in rows]
        for ax, y in ((left, err), (right, sec)):
            ax.plot(d, y, color=color, marker=marker, markersize=6, linewidth=2, label=name,
                    markeredgecolor="white", markeredgewidth=1)
            dy = nudge.get(key, 0) if ax is left else 0
            ax.annotate(name, (d[-1], y[-1]), xytext=(6, dy), textcoords="offset points",
                        va="center", fontsize=7.5, color=INK)
    for ax in (left, right):
        style(ax)
        ax.set_xscale("log")
        ax.set_xticks(d, [str(x) for x in d])
        ax.set_xlabel("Number of assets d", fontsize=8.5, color=INK)
        ax.set_xlim(0.8, 160)
    left.set_ylim(bottom=0)
    left.set_ylabel("Price error (% of reference)", fontsize=8.5, color=INK)
    left.set_title("Accuracy of today's price", fontsize=9.5, color=INK, loc="left")
    right.set_yscale("log")
    right.set_ylabel("Wall time (seconds)", fontsize=8.5, color=INK)
    right.set_title("Cost of today's price", fontsize=9.5, color=INK, loc="left")
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---- Experiment 2 -------------------------------------------------------------------------


def dynamic_rows():
    rows = []
    for r in load("nested_d*.json"):
        label = f"Nested MC, K={r['inner']:,}" + (" (stepped)" if "stepped" in r["method"] else "")
        rows.append({**r, "label": label, "setup_seconds": 0.0,
                     "per_node_seconds": r["seconds_per_node"]})
    by_key = {}
    for folder, suffix in ((OUT, ""), (ABLATION, FREE)):
        for r in load("bsde_dynamic_d*.json", folder):
            by_key.setdefault((r["dimension"], r["method"], suffix), []).append(r)
    metrics = ["value_rmse", "value_rmse_pct_of_v0", "value_rmse_last_quarter",
               "delta_rel_rmse_pct", "delta_rel_rmse_pct_last_quarter", "pnl_std",
               "pnl_std_exact_delta", "pnl_std_vs_exact_delta", "pfe95_max_abs_error",
               "ee_max_abs_error", "fit_seconds", "inference_seconds"]
    for (d, kind, suffix), fits in by_key.items():
        avg = {m: float(np.mean([f[m] for f in fits])) for m in metrics}
        rows.append({"dimension": d, "method": kind + ("_free" if suffix else ""),
                     "label": LABEL[kind] + suffix, "seeds": len(fits),
                     "nodes": fits[0]["nodes"], "v0_exact": fits[0]["v0_exact"],
                     "parameters": fits[0]["parameters"],
                     "pfe95": np.mean([f["pfe95"] for f in fits], axis=0).tolist(),
                     "pfe95_exact": fits[0]["pfe95_exact"], **avg,
                     "seconds": avg["fit_seconds"] + avg["inference_seconds"],
                     "setup_seconds": avg["fit_seconds"],
                     "per_node_seconds": avg["inference_seconds"] / fits[0]["nodes"]})
    return rows


def pfe_figure(rows, d, path):
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    exact = next(r for r in rows if r["dimension"] == d and "pfe95_exact" in r)["pfe95_exact"]
    n = len(exact)
    t = np.arange(n) / n
    ax.plot(t, exact, color=INK, linewidth=2, label="Exact")
    for shift, (label, color, marker) in zip((-0.01, 0.0, 0.01), (
            ("Nested MC, K=100", BLUE, "o"), (LABEL["mlp"], ORANGE, "s"),
            (LABEL["kan"], AQUA, "D")), strict=True):
        r = next((x for x in rows if x["dimension"] == d and x["label"] == label), None)
        if r is None:
            continue
        ax.plot(t + shift, r["pfe95"], color=color, linewidth=0, marker=marker, markersize=5,
                markeredgecolor="white", markeredgewidth=1, label=label)
    style(ax)
    ax.set_xlabel("Exposure date t (years)", fontsize=8.5, color=INK)
    ax.set_ylabel("95% PFE (dollars)", fontsize=8.5, color=INK)
    ax.set_title(f"Potential future exposure profile, {d} assets", fontsize=9.5, color=INK,
                 loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---- Experiment 3 -------------------------------------------------------------------------


def bootstrap_std_gap(pnl, ref, draws=2000, seed=0):
    """95% interval for std(pnl) - std(ref) on the same paths (paired bootstrap)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(pnl), size=(draws, len(pnl)))
    gaps = pnl[idx].std(axis=1, ddof=1) - ref[idx].std(axis=1, ddof=1)
    return float(np.quantile(gaps, 0.025)), float(np.quantile(gaps, 0.975))


def hedge_rows(prefix="hedge", ablation=True):
    """Experiment 3: one row per method and dimension."""
    rows = []
    for ref_info in load(f"{prefix}_reference_d*.json"):
        d = ref_info["dimension"]
        ref_price = ref_info["reference"]["price"]
        best = np.load(OUT / f"{prefix}_d{d}_nested_k10000.npz")["pnl"]
        entries = []
        for r in load(f"{prefix}_d{d}_nested_k*.json") + load(f"{prefix}_d{d}_levy.json"):
            label = ("Levy moment matching" if r["method"] == "levy"
                     else f"Nested MC, K={int(r['method'].split('k')[-1]):,}")
            pnl = np.load(OUT / f"{prefix}_d{d}_{r['method']}.npz")["pnl"]
            price = ref_info["levy_price"] if r["method"] == "levy" else None
            entries.append((label, r["method"], [pnl], r["seconds"], 0.0, r["seconds_per_node"],
                            [price] if price is not None else []))
        sources = ((OUT, ""), (ABLATION, FREE)) if ablation else ((OUT, ""),)
        for (kind, folder, suffix) in [(k, f, s) for f, s in sources for k in ("mlp", "kan")]:
            fits = load(f"{prefix}_d{d}_{kind}_s*.json", folder)
            if not fits:
                continue
            pnls = [np.load(folder / f"{prefix}_d{d}_{kind}_s{f['seed']}.npz")["pnl"]
                    for f in fits]
            fit_s = float(np.mean([f["fit_seconds"] for f in fits]))
            inf_s = float(np.mean([f["inference_seconds"] for f in fits]))
            entries.append((LABEL[kind] + suffix, kind + ("_free" if suffix else ""), pnls,
                            fit_s + inf_s, fit_s, inf_s / fits[0]["nodes"],
                            [f["price"] for f in fits]))
        for label, method, pnls, seconds, setup, per_node, prices in entries:
            gaps = [bootstrap_std_gap(p, best) for p in pnls]
            rows.append({
                "dimension": d, "label": label, "method": method, "seeds": len(pnls),
                "pnl_std": float(np.mean([p.std(ddof=1) for p in pnls])),
                "excess_std": float(np.mean([p.std(ddof=1) - best.std(ddof=1) for p in pnls])),
                "excess_ci": (float(np.mean([g[0] for g in gaps])),
                              float(np.mean([g[1] for g in gaps]))),
                "tracking": float(np.mean([(p - best).std(ddof=1) for p in pnls])),
                "seconds": seconds, "setup_seconds": setup, "per_node_seconds": per_node,
                "price_error_pct": (float(np.mean([abs(x - ref_price) for x in prices]))
                                    / ref_price * 100 if prices else None),
                "ref_price": ref_price, "ref_se": ref_info["reference"]["price_se"],
            })
    return rows


def hedge_figure(rows, d, path):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    group = [r for r in rows if r["dimension"] == d]
    nested = sorted((r for r in group if r["method"].startswith("nested")),
                    key=lambda r: r["seconds"])
    ax.plot([r["seconds"] for r in nested], [r["pnl_std"] for r in nested], color=BLUE,
            linewidth=2, marker="o", markersize=6, markeredgecolor="white", label="Nested MC")
    for r in nested:
        ax.annotate(f"K={r['method'].split('k')[-1]}", (r["seconds"], r["pnl_std"]),
                    xytext=(5, 4), textcoords="offset points", fontsize=7, color=MUTED)
    for method, color, marker in (("levy", YELLOW, "^"), ("mlp", ORANGE, "s"), ("kan", AQUA, "D")):
        r = next((x for x in group if x["method"] == method), None)
        if r is None:
            continue
        ax.plot([max(r["seconds"], 1e-3)], [r["pnl_std"]], color=color, marker=marker,
                markersize=8, linewidth=0, markeredgecolor="white", label=r["label"])
        ax.annotate(r["label"], (max(r["seconds"], 1e-3), r["pnl_std"]), xytext=(6, -10),
                    textcoords="offset points", fontsize=7.5, color=INK)
    style(ax)
    ax.margins(x=0.12, y=0.12)
    ax.set_xscale("log")
    ax.set_xlabel("Time to compute every hedge ratio (seconds, incl. training)", fontsize=8.5,
                  color=INK)
    ax.set_ylabel("Std of hedged P&L (dollars)", fontsize=8.5, color=INK)
    ax.set_title(f"Delta-hedging an arithmetic basket call, {d} assets, 20 rebalances",
                 fontsize=9.5, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fmt(x, digits=3):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{digits}f}"


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    srows = static_table()
    lines = ["## Experiment 1: static price and delta today (arithmetic basket call)", "",
             "| d | Reference (SE) | MC 10⁵ err | MC 10⁵ s | MLP err | MLP Δ err % | MLP s "
             "| KAN err | KAN Δ err % | KAN s |", "|" + "---|" * 10]
    for r in srows:
        lines.append(
            f"| {r['d']} | {r['ref_price']:.4f} ({r['ref_se']:.4f})"
            f" | {fmt(r.get('mc100000_err'), 4)}"
            f" | {fmt(r.get('mc100000_sec'), 2)} | {fmt(r.get('mlp_err'), 4)}"
            f" | {fmt(100 * r.get('mlp_delta_err', np.nan), 2)} | {fmt(r.get('mlp_sec'), 0)}"
            f" | {fmt(r.get('kan_err'), 4)} | {fmt(100 * r.get('kan_delta_err', np.nan), 2)}"
            f" | {fmt(r.get('kan_sec'), 0)} |"
        )
    if srows:
        static_figure(srows, FIGURES / "bsde_static.png")

    drows = dynamic_rows()
    lines += ["", "## Experiment 2: value and delta at every node (geometric basket call)", "",
              "| d | Method | V RMSE | V RMSE % V0 | Δ rel err % | Δ rel err % (last quarter) "
              "| Hedge P&L std | vs exact-Δ hedge | PFE95 max err | Training (s) | s / node |",
              "|" + "---|" * 11]
    for d in sorted({r["dimension"] for r in drows}):
        group = [r for r in drows if r["dimension"] == d]
        exact_std = group[0].get("pnl_std_exact_delta")
        for r in sorted(group, key=lambda x: x["label"]):
            lines.append(
                f"| {d} | {r['label']} | {r['value_rmse']:.4f} | {r['value_rmse_pct_of_v0']:.2f}"
                f" | {r['delta_rel_rmse_pct']:.2f} | {r['delta_rel_rmse_pct_last_quarter']:.2f}"
                f" | {r['pnl_std']:.4f} | {r['pnl_std_vs_exact_delta']:.4f}"
                f" | {r['pfe95_max_abs_error']:.4f} | {fmt(r['setup_seconds'] or None, 0)}"
                f" | {r['per_node_seconds']:.2e} |"
            )
        lines.append(f"| {d} | Exact delta (hedge floor) | | | | | {exact_std:.4f} | | | | |")
    if drows:
        pfe_figure(drows, max(r["dimension"] for r in drows), FIGURES / "bsde_dynamic_pfe.png")

    hrows = hedge_rows()
    lines += ["", "## Experiment 3: delta hedging the arithmetic basket (no closed form)", "",
              "| d | Method | Price err % | Hedged P&L std | Excess std vs K=10,000 [95% CI] "
              "| Tracking vs K=10,000 | Training (s) | Hedge-ratio time (s) | s / node |",
              "|" + "---|" * 9]
    for d in sorted({r["dimension"] for r in hrows}):
        group = [r for r in hrows if r["dimension"] == d]
        for r in sorted(group, key=lambda x: x["label"]):
            lo, hi = r["excess_ci"]
            lines.append(
                f"| {d} | {r['label']} | {fmt(r['price_error_pct'], 2)} | {r['pnl_std']:.4f}"
                f" | {r['excess_std']:+.4f} [{lo:+.4f}, {hi:+.4f}] | {r['tracking']:.4f}"
                f" | {fmt(r['setup_seconds'] or None, 0)}"
                f" | {r['seconds'] - r['setup_seconds']:.2f} | {r['per_node_seconds']:.2e} |"
            )
    if hrows:
        hedge_figure(hrows, max(r["dimension"] for r in hrows), FIGURES / "bsde_hedge.png")
    text = "\n".join(lines) + "\n"
    (OUT / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
