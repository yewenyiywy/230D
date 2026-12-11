"""Tables and figures for the ranking-contract experiments (Section 5.2 of the paper)."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .ranking import RankingMarket
from .ranking_run import OUT, hedge_pnl, hourly_nodes
from .summarize import BLUE, FIGURES, GRID, INK, MUTED, ORANGE, style

LABEL = {"mlp": "Deep BSDE + MLP", "kan": "Deep BSDE + KAN", "mlp_grad": "Deep BSDE + MLP, Δ = ∇p"}
HOUR_5D, HOUR_6H = 48, 162  # the two decision times of the ranking model in Section 5.3
BOOT = 2000


def load(name):
    meta = json.loads((OUT / f"{name}.json").read_text())
    arrays = np.load(OUT / f"{name}.npz")
    return meta, {k: arrays[k] for k in arrays.files}


def fits(week):
    out = {}
    for path in sorted(OUT.glob(f"fit_{week}_*.json")):
        meta, arrays = load(path.stem)
        key = meta["method"] + ("_grad" if meta["grad"] else "")
        out.setdefault(key, []).append((meta, arrays))
    return out


def rmse(a, b):
    return float(np.sqrt(((a - b) ** 2).mean()))


def rel(a, b):
    return float(np.sqrt(((a - b) ** 2).sum() / (b**2).sum()))


def pnl_std(market, paths, p0, deltas):
    """Standard deviation of each outcome's hedged P&L across paths, averaged over outcomes,
    in cents per $1 contract; also the per-path pooled residuals for the bootstrap."""
    pnl = hedge_pnl(market, paths, p0, deltas)
    return float(100 * pnl.std(0, ddof=1).mean()), pnl


def boot_ratio(pnl, base, rng):
    """Paired bootstrap over paths of the ratio of mean outcome std to the base's."""
    n = len(pnl)
    draws = []
    for _ in range(BOOT):
        idx = rng.integers(0, n, n)
        draws.append(pnl[idx].std(0, ddof=1).mean() / base[idx].std(0, ddof=1).mean())
    return np.quantile(draws, [0.025, 0.975]).tolist()


# ---- simulated week ------------------------------------------------------------------------


def simulated():
    ref_meta, ref = load("reference")
    market = RankingMarket.from_dict(ref_meta["market"])
    paths = ref["paths"]
    times, _ = hourly_nodes(market, paths)
    late = times >= market.maturity - 24 / (365 * 24)
    p0 = ref["prices"][0]  # common premium; does not affect dispersion
    base_std, base = pnl_std(market, paths, p0, ref["deltas"])
    unhedged_std, _ = pnl_std(market, paths, p0, None)
    rng = np.random.default_rng(0)
    rows = [
        {"label": "No hedge", "pnl_std": unhedged_std},
        {
            "label": f"Conditional MC, {ref_meta['draws']:,} draws (reference)",
            "pnl_std": base_std,
            "seconds_per_node": ref_meta["seconds_per_node"],
        },
    ]
    for kind, draws in (("lr", 1000), ("lr", 10_000), ("cond", 1000)):
        meta, arr = load(f"mc_{kind}_{draws}")
        name = "Plain MC, LR delta" if kind == "lr" else "Conditional MC"
        std, pnl = pnl_std(market, paths, p0, arr["deltas"])
        rows.append(
            {
                "label": f"{name}, {draws:,} draws",
                "price_rmse_cents": 100 * rmse(arr["prices"], ref["prices"]),
                "price_rmse_last_day_cents": 100 * rmse(arr["prices"][late], ref["prices"][late]),
                "delta_rel_pct": 100 * rel(arr["deltas"], ref["deltas"]),
                "pnl_std": std,
                "pnl_ratio_ci": boot_ratio(pnl, base, rng),
                "seconds_per_node": meta["seconds_per_node"],
            }
        )
    for key, runs in fits(ref_meta["week"]).items():
        metrics = []
        for meta, arr in runs:
            std, pnl = pnl_std(market, paths, p0, arr["deltas"])
            metrics.append(
                {
                    "price_rmse_cents": 100 * rmse(arr["prices"], ref["prices"]),
                    "price_rmse_last_day_cents": 100
                    * rmse(arr["prices"][late], ref["prices"][late]),
                    "price0_abs_cents": 100
                    * float(np.abs(arr["prices"][0] - ref["prices"][0]).mean()),
                    "delta_rel_pct": 100 * rel(arr["deltas"], ref["deltas"]),
                    "pnl_std": std,
                    "fit_seconds": meta["fit_seconds"],
                    "seconds_per_node": meta["inference_seconds"] / meta["nodes"],
                    "pnl": pnl,
                }
            )
        avg = {k: float(np.mean([m[k] for m in metrics])) for k in metrics[0] if k != "pnl"}
        rows.append(
            {
                "label": LABEL[key],
                "key": key,
                "seeds": len(runs),
                "parameters": runs[0][0]["parameters"],
                **avg,
                "pnl_ratio_ci": boot_ratio(metrics[0]["pnl"], base, rng),
            }
        )
    return {
        "week": ref_meta["week"],
        "nodes": ref_meta["nodes"],
        "paths": ref_meta["paths"],
        "vol": market.vol.tolist(),
        "names": list(market.names),
        "rows": rows,
    }


# ---- realised weeks ------------------------------------------------------------------------


def brier(prices, outcome):
    return ((prices - outcome) ** 2).sum(-1)


def realised():
    weeks = sorted(p.stem.removeprefix("real_") for p in OUT.glob("real_*.json"))
    per_week, pnl = [], {}
    for week in weeks:
        meta, arr = load(f"real_{week}")
        market = RankingMarket.from_dict(meta["market"])
        path = arr["path"][None]
        win = market.payoff(path[0, -1])
        leader = market.payoff(path[0, :-1])  # current leader each hour
        models = {
            "reference": (arr["ref_prices"], arr["ref_deltas"]),
            "lr": (arr["lr_prices"], arr["lr_deltas"]),
        }
        for key, runs in fits(week).items():
            for _, arr_f in runs:
                models.setdefault(key, [])
                models[key].append((arr_f["real_prices"], arr_f["real_deltas"]))
        row = {
            "week": week,
            "winner": meta["winner"][0],
            "calibrated_vol": float(np.mean(market.vol)),
            "realised_vol": float(np.mean(meta["realised_vol"])),
            "brier": {
                "uniform": float(brier(np.full(8, 1 / 8), win)),
                "leader": float(brier(leader, win).mean()),
            },
            "brier_5d": {"leader": float(brier(leader[HOUR_5D], win))},
            "brier_6h": {"leader": float(brier(leader[HOUR_6H], win))},
            "price_rmse_vs_reference_cents": {},
        }
        unhedged = hedge_pnl(market, path, arr["ref_prices"][0], None)[0]
        pnl.setdefault("No hedge", []).append(unhedged)
        for key, value in models.items():
            runs = value if isinstance(value, list) else [value]
            prices = np.mean([r[0] for r in runs], axis=0)
            row["brier"][key] = float(brier(prices, win).mean())
            row["brier_5d"][key] = float(brier(prices[HOUR_5D], win))
            row["brier_6h"][key] = float(brier(prices[HOUR_6H], win))
            if key != "reference":
                row["price_rmse_vs_reference_cents"][key] = float(
                    np.mean([100 * rmse(r[0], arr["ref_prices"]) for r in runs])
                )
            # Short each outcome at the reference opening price and hedge with this model's delta.
            hedged = np.mean(
                [hedge_pnl(market, path, arr["ref_prices"][0], r[1])[0] for r in runs], axis=0
            )
            pnl.setdefault(key, []).append(hedged)
        per_week.append(row)
    # Only methods run on every week are compared (the gradient variant ran on one).
    pnl = {k: np.array(v) for k, v in pnl.items() if len(v) == len(weeks)}
    rms = {k: float(100 * np.sqrt((v**2).mean())) for k, v in pnl.items()}
    rng = np.random.default_rng(1)
    ci = {}
    for k, v in pnl.items():
        draws = []
        for _ in range(BOOT):
            idx = rng.integers(0, len(v), len(v))
            draws.append(np.sqrt((v[idx] ** 2).mean() / (pnl["No hedge"][idx] ** 2).mean()))
        ci[k] = np.quantile(draws, [0.025, 0.975]).tolist()
    keys = [k for k in per_week[0]["brier"] if k in pnl or k in ("uniform", "leader")]
    mean = lambda field, k: float(np.mean([w[field][k] for w in per_week if k in w[field]]))  # noqa: E731
    return {
        "weeks": per_week,
        "brier_mean": {k: mean("brier", k) for k in keys},
        "brier_5d_mean": {k: mean("brier_5d", k) for k in per_week[0]["brier_5d"]},
        "brier_6h_mean": {k: mean("brier_6h", k) for k in per_week[0]["brier_6h"]},
        "price_rmse_vs_reference_cents": {
            k: float(
                np.mean(
                    [
                        w["price_rmse_vs_reference_cents"][k]
                        for w in per_week
                        if k in w["price_rmse_vs_reference_cents"]
                    ]
                )
            )
            for k in per_week[0]["price_rmse_vs_reference_cents"]
        },
        "hedge_rms_cents": rms,
        "hedge_ratio_ci_by_contract": ci,
        "contracts": int(pnl["No hedge"].size),
    }


# ---- figures -------------------------------------------------------------------------------


def week_figure(week, path):
    meta, arr = load(f"real_{week}")
    market = RankingMarket.from_dict(meta["market"])
    runs = fits(week)["mlp"]
    bsde = np.mean([r[1]["real_prices"] for r in runs], axis=0)
    ref = arr["ref_prices"]
    winner = market.names.index(meta["winner"][0])
    others = ref.mean(0)
    others[winner] = -1
    favourite = int(others.argmax())  # the other coin the market should have favoured most
    hours = np.arange(market.steps)
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    style(ax)
    for j in range(market.dimension):
        if j in (winner, favourite):
            continue
        ax.plot(hours, ref[:, j], color=GRID, lw=1.0, zorder=1)
    highlight = [(winner, BLUE)] + ([(favourite, ORANGE)] if favourite != winner else [])
    for j, colour in highlight:
        ax.plot(hours, ref[:, j], color=colour, lw=1.0, ls=(0, (2, 2)), zorder=2)
        ax.plot(hours, bsde[:, j], color=colour, lw=2.0, zorder=3)
        ax.annotate(
            market.names[j],
            (hours[-1], bsde[-1, j]),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=INK,
        )
    ax.axvline(HOUR_5D, color=MUTED, lw=0.6, ls=":")
    ax.axvline(HOUR_6H, color=MUTED, lw=0.6, ls=":")
    ax.set_xlim(0, 175)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Hours since the week opened", fontsize=8, color=MUTED)
    ax.set_ylabel("Price of $1 outcome", fontsize=8, color=MUTED)
    ax.plot([], [], color=INK, lw=2.0, label="Deep BSDE + MLP")
    ax.plot([], [], color=INK, lw=1.0, ls=(0, (2, 2)), label="Conditional MC reference")
    ax.plot([], [], color=GRID, lw=1.0, label="Other six coins (reference)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def hedge_figure(sim, real, path):
    labels = [
        "No hedge",
        "Plain MC, 10⁴ draws",
        "Deep BSDE + MLP",
        "Deep BSDE + KAN",
        "Reference delta",
    ]
    sim_rows = {r["label"]: r["pnl_std"] for r in sim["rows"]}
    sim_vals = [
        sim_rows["No hedge"],
        sim_rows["Plain MC, LR delta, 10,000 draws"],
        sim_rows.get(LABEL["mlp"]),
        sim_rows.get(LABEL["kan"]),
        next(r["pnl_std"] for r in sim["rows"] if "reference" in r["label"]),
    ]
    rms = real["hedge_rms_cents"]
    real_vals = [rms["No hedge"], rms["lr"], rms.get("mlp"), rms.get("kan"), rms["reference"]]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), sharey=False)
    colours = [MUTED, ORANGE, BLUE, "#00b894", INK]
    for ax, vals, title in (
        (axes[0], sim_vals, "500 simulated weeks"),
        (axes[1], real_vals, "8 realised weeks, 64 contracts"),
    ):
        style(ax)
        ax.grid(axis="x", visible=False)
        y = np.arange(len(labels))[::-1]
        ax.barh(y, [v or 0 for v in vals], color=colours, height=0.62)
        for yy, v in zip(y, vals, strict=True):
            if v is not None:
                ax.text(v, yy, f" {v:.1f}", va="center", fontsize=7.5, color=INK)
        ax.set_yticks(y, labels if ax is axes[0] else [""] * len(labels), fontsize=7.5)
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")
        ax.set_xlim(0, max(v for v in vals if v) * 1.22)
        ax.set_xlabel("Hedged P&L, ¢ per $1 contract", fontsize=7.5, color=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    sim = simulated()
    real = realised()
    for r in sim["rows"]:
        r.pop("pnl", None)
    (OUT / "summary.json").write_text(
        json.dumps({"simulated": sim, "realised": real}, indent=2) + "\n"
    )
    FIGURES.mkdir(parents=True, exist_ok=True)
    # The week where the current leader was the worst guide to the winner.
    shown = max(real["weeks"], key=lambda w: w["brier"]["leader"])["week"]
    real["figure_week"] = shown
    (OUT / "summary.json").write_text(
        json.dumps({"simulated": sim, "realised": real}, indent=2) + "\n"
    )
    week_figure(shown, FIGURES / "bsde_ranking_week.png")
    hedge_figure(sim, real, FIGURES / "bsde_ranking_hedge.png")
    print(
        json.dumps(
            {
                "simulated": sim["rows"],
                "brier": real["brier_mean"],
                "brier_5d": real["brier_5d_mean"],
                "brier_6h": real["brier_6h_mean"],
                "hedge_rms": real["hedge_rms_cents"],
                "price_rmse_real": real["price_rmse_vs_reference_cents"],
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
