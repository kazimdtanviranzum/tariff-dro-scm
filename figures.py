"""
figures.py
==========
Regenerates every figure used in the manuscript from the live model runs and
writes them to ../results/ as 300-dpi PNGs.  Run after the code is in place:

    python figures.py

Figures
  fig1_tariff_path.png      realized tariff-regime timeline + per-lane tariff rates
  fig2_belief_radius.png    belief confidence and Wasserstein radius over the backtest
  fig3_cumulative_cost.png  cumulative realized cost by policy
  fig4_policy_bars.png      total cost (operating vs switching) + reconfiguration count
  fig5_price_robustness.png DRO objective & worst-case expected cost vs radius epsilon
  fig6_materiality.png      responsiveness/stability trade-off (materiality sweep)

All figures are derived from synthetic-but-calibrated data; see config.py.
"""

from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from config import Instance, REGIMES, TARIFF, ORIGINS
from data_generation import build_testbed
from dro_model import DROReconfigurationModel
from nlp_belief import BeliefModel
from backtest import run_backtest, onehot, REGIME_IDX
from experiments import value_metrics, epsilon_sweep, materiality_sweep

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS, exist_ok=True)

# muted, print-friendly palette
C = {"ADAPTIVE": "#1b4965", "STATIC_DRO": "#c44536", "STOCHASTIC": "#5fa8d3",
     "DETERMIN": "#e09f3e", "REACTIVE": "#7a6c5d", "ORACLE": "#2a9d8f"}
REGIME_BAND = {"R0": "#f7fbff", "R1": "#e3eef7", "R2": "#cfe0ee",
               "R3": "#f6d6c2", "R4": "#dbeee4", "R5": "#f3b0a0"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 120})


def _shade_regimes(ax, dates, regimes):
    start = 0
    lo, hi = ax.get_ylim()
    for i in range(1, len(dates) + 1):
        if i == len(dates) or regimes[i] != regimes[start]:
            ax.axvspan(start - 0.5, i - 0.5, color=REGIME_BAND[regimes[start]],
                       zorder=0)
            mid = (start + i - 1) / 2
            ax.text(mid, lo + 0.04 * (hi - lo), regimes[start], ha="center",
                    va="bottom", fontsize=8, color="#555")
            start = i


def fig1_tariff_path(tb):
    fig, ax = plt.subplots(figsize=(9, 3.2))
    x = np.arange(len(tb.dates))
    for o in ORIGINS:
        series = [TARIFF[r][o] * 100 for r in tb.regime]
        ax.plot(x, series, label=o, linewidth=1.8)
    ax.set_ylabel("ad-valorem tariff (%)")
    ax.set_xlabel("month index (2018-01 = 0)")
    ax.axvline(60 - 0.5, color="k", linestyle="--", linewidth=1)
    ax.text(60 - 1, ax.get_ylim()[1] * 0.92, "train | backtest",
            ha="right", fontsize=8)
    ax.legend(ncol=4, frameon=False, loc="upper left")
    ax.set_title("Realized tariff path by sourcing lane (calibrated synthetic regimes)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "fig1_tariff_path.png"), dpi=300)
    plt.close(fig)


def fig2_belief_radius(tb, split=60):
    bm = BeliefModel().fit(tb.signals[:split], tb.next_regime_idx[:split])
    idx = np.arange(split, len(tb.dates))
    conf, eps = [], []
    for t in idx:
        b = bm.predict_belief(tb.signals[t])
        conf.append(b.confidence); eps.append(b.eps)
    dates = [tb.dates[t] for t in idx]
    regimes = [tb.regime[t] for t in idx]

    fig, ax = plt.subplots(figsize=(9, 3.4))
    xx = np.arange(len(idx))
    ax.set_ylim(0, 1.0)
    _shade_regimes(ax, dates, regimes)
    ax.plot(xx, conf, color="#1b4965", linewidth=1.8, label="belief confidence")
    ax2 = ax.twinx()
    ax2.plot(xx, eps, color="#c44536", linewidth=1.8, label="Wasserstein radius $\\epsilon_t$")
    ax2.set_ylabel("radius $\\epsilon_t$", color="#c44536")
    ax2.spines["top"].set_visible(False)
    ax.set_ylabel("confidence", color="#1b4965")
    step = max(1, len(xx) // 8)
    ax.set_xticks(xx[::step]); ax.set_xticklabels(dates[::step], rotation=45, ha="right")
    ax.set_title("Belief confidence and modulated ambiguity radius over the backtest", pad=12)
    l1, lab1 = ax.get_legend_handles_labels()
    l2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lab1 + lab2, frameon=False, loc="upper center",
              ncol=2, fontsize=8, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "fig2_belief_radius.png"), dpi=300)
    plt.close(fig)


def fig3_cumulative_cost(out):
    log = out["log"]; dates = out["dates"]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    order = ["ADAPTIVE", "REACTIVE", "STOCHASTIC", "DETERMIN", "STATIC_DRO"]
    oracle_cum = np.cumsum([e["total_cost"] for e in log["ORACLE"]])
    for pol in order:
        cum = np.cumsum([e["total_cost"] for e in log[pol]])
        regret = (cum - oracle_cum) / 1e3
        ax.plot(np.arange(len(cum)), regret, label=pol, color=C[pol],
                linewidth=2.2 if pol == "ADAPTIVE" else 1.4)
    ax.axhline(0, color="#2a9d8f", linestyle="--", linewidth=1.2,
               label="clairvoyant lower bound (=0)")
    step = max(1, len(dates) // 8)
    ax.set_xticks(np.arange(len(dates))[::step])
    ax.set_xticklabels(dates[::step], rotation=45, ha="right")
    ax.set_ylabel("cumulative regret vs clairvoyant (USD, thousands)")
    ax.set_title("Cumulative regret by policy relative to the clairvoyant lower bound", pad=12)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "fig3_cumulative_cost.png"), dpi=300)
    plt.close(fig)


def fig4_policy_bars(out):
    summ = out["summary"]
    order = ["ORACLE", "ADAPTIVE", "REACTIVE", "STOCHASTIC", "DETERMIN", "STATIC_DRO"]
    op = [(summ[p]["total_cost"] - summ[p]["total_switch_cost"]) / 1e6 for p in order]
    sw = [summ[p]["total_switch_cost"] / 1e6 for p in order]
    rc = [summ[p]["n_reconfigurations"] for p in order]

    fig, ax = plt.subplots(figsize=(9, 3.8))
    x = np.arange(len(order))
    ax.bar(x, op, color="#5fa8d3", width=0.6, label="operating + sourcing")
    ax.bar(x, sw, bottom=op, color="#c44536", width=0.6, label="switching")
    ax.set_xticks(x); ax.set_xticklabels(order, rotation=20)
    ax.set_ylabel("total realized cost (USD, millions)")
    ax.set_ylim(min(op) * 0.985, max(np.add(op, sw)) * 1.005)
    for xi, (o, s, r) in enumerate(zip(op, sw, rc)):
        ax.text(xi, o + s, f"{r} cfgs", ha="center", va="bottom", fontsize=8)
    ax.set_title("Cost decomposition and reconfiguration count by policy")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "fig4_policy_bars.png"), dpi=300)
    plt.close(fig)


def fig5_price_robustness():
    inst = Instance(); model = DROReconfigurationModel(inst)
    y0 = model.solve(onehot(REGIME_IDX["R2"]), eps=0.0).active
    phat = np.array([0.03, 0.03, 0.10, 0.10, 0.40, 0.34]); phat /= phat.sum()
    rows = epsilon_sweep(phat, y0,
                         eps_grid=[0, .02, .04, .06, .08, .10, .12, .14,
                                   .16, .18, .20, .24, .28, .32])
    eps = [r["eps"] for r in rows]
    obj = [r["objective"] / 1e3 for r in rows]
    wc = [r["worstcase_expected_cost"] / 1e3 for r in rows]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(eps, obj, "-o", color="#1b4965", ms=4, label="DRO objective")
    ax.plot(eps, wc, "-s", color="#c44536", ms=4, label="worst-case expected recourse cost")
    # annotate config switches
    last = None
    for r in rows:
        if r["config"] != last:
            ax.annotate(r["config"], (r["eps"], r["objective"] / 1e3),
                        textcoords="offset points", xytext=(0, 8),
                        fontsize=7, ha="center", color="#333")
            last = r["config"]
    ax.set_xlabel("Wasserstein radius $\\epsilon$")
    ax.set_ylabel("cost (USD, thousands)")
    ax.set_title("Price of robustness: cost and reconfiguration vs ambiguity radius")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "fig5_price_robustness.png"), dpi=300)
    plt.close(fig)


def fig6_materiality():
    rows = materiality_sweep()
    m = [r["materiality"] / 1e3 for r in rows]
    tot = [r["total_cost"] / 1e6 for r in rows]
    rc = [r["n_reconfigurations"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(m, tot, "-o", color="#1b4965", ms=4, label="total realized cost")
    ax.set_xlabel("materiality threshold (USD, thousands)")
    ax.set_ylabel("total cost (USD, millions)", color="#1b4965")
    ax2 = ax.twinx()
    ax2.plot(m, rc, "-s", color="#e09f3e", ms=4, label="# reconfigurations")
    ax2.set_ylabel("# reconfigurations", color="#e09f3e")
    ax2.spines["top"].set_visible(False)
    ax.set_title("Responsiveness vs stability: effect of the materiality filter")
    l1, lab1 = ax.get_legend_handles_labels()
    l2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lab1 + lab2, frameon=False, fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "fig6_materiality.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    tb = build_testbed(seed=7)
    out = run_backtest(seed=7)
    fig1_tariff_path(tb)
    fig2_belief_radius(tb)
    fig3_cumulative_cost(out)
    fig4_policy_bars(out)
    fig5_price_robustness()
    fig6_materiality()
    print("Wrote figures to", os.path.abspath(RESULTS))
    for f in sorted(os.listdir(RESULTS)):
        print("  ", f)
