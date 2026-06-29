"""
extended_experiments.py
=======================
Additional, novel analyses that deepen the four research questions:

  (A) Component ablation: isolate the marginal contribution of the leading
      signal, the radius modulation, the robustness term, and the horizon
      amortization, by selectively disabling each.
  (B) Robustness to signal quality: how the adaptive policy's advantage over a
      non-robust point-forecast policy changes as the text signal degrades
      (more misleading months). On-thesis prediction: robustness helps MORE as
      evidence worsens.
  (C) Tail-risk analysis: worst-month cost, monthly-cost CVaR, and cost incurred
      specifically during the novel severe-regime (R5) window, per policy.
  (D) Radius-bound sensitivity: realized cost over a grid of (eps_min, eps_max),
      showing the result is not an artifact of one radius setting.
  (E) Belief-model calibration: out-of-sample confusion matrix and a reliability
      (calibration) diagram.
  (F) Value of lead time: how much earlier signal information is worth.

Everything is produced by the same engine used in the paper; run:
    python extended_experiments.py
Figures are written to ../results/.
"""
from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import REGIMES
from backtest import run_backtest

RES = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RES, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 120})
SEEDS = [7, 11, 13, 21, 42]


def _gap_to_oracle(summary, pol):
    return (summary[pol]["total_cost"] / summary["ORACLE"]["total_cost"] - 1) * 100


# --------------------------------------------------------------------------- #
# (A) Ablation
# --------------------------------------------------------------------------- #
def ablation(seed: int = 7):
    eps_med = run_backtest(seed=seed)["eps_static"]   # in-sample median radius
    rows = []
    # full adaptive
    full = run_backtest(seed=seed)
    rows.append(("Full framework (signal + modulation + horizon)",
                 full["summary"]["ADAPTIVE"]["total_cost"],
                 full["summary"]["ADAPTIVE"]["n_reconfigurations"]))
    # minus radius modulation -> fixed radius at the in-sample median
    fix = run_backtest(seed=seed, eps_min=eps_med, eps_max=eps_med)
    rows.append(("\u2212 radius modulation (fixed \u03b5)",
                 fix["summary"]["ADAPTIVE"]["total_cost"],
                 fix["summary"]["ADAPTIVE"]["n_reconfigurations"]))
    # minus robustness -> eps = 0 (stochastic center, still uses signal+horizon)
    noR = run_backtest(seed=seed, eps_min=0.0, eps_max=0.0)
    rows.append(("\u2212 robustness (\u03b5 = 0)",
                 noR["summary"]["ADAPTIVE"]["total_cost"],
                 noR["summary"]["ADAPTIVE"]["n_reconfigurations"]))
    # minus horizon -> myopic (H = 1)
    noH = run_backtest(seed=seed, horizon=1.0)
    rows.append(("\u2212 horizon amortization (H = 1)",
                 noH["summary"]["ADAPTIVE"]["total_cost"],
                 noH["summary"]["ADAPTIVE"]["n_reconfigurations"]))
    # minus signal -> historical center + fixed radius (= static DRO)
    rows.append(("\u2212 leading signal (static-DRO)",
                 full["summary"]["STATIC_DRO"]["total_cost"],
                 full["summary"]["STATIC_DRO"]["n_reconfigurations"]))
    orc = full["summary"]["ORACLE"]["total_cost"]
    return [(name, cost, rc, (cost / orc - 1) * 100) for name, cost, rc in rows], orc


# --------------------------------------------------------------------------- #
# (B) Robustness to signal quality
# --------------------------------------------------------------------------- #
def signal_quality_sweep(grid=(0.05, 0.12, 0.20, 0.30, 0.40, 0.50)):
    out = []
    for mp in grid:
        adv, sto, sta = [], [], []
        for sd in SEEDS:
            r = run_backtest(seed=sd, mislead_prob=mp)
            adv.append(_gap_to_oracle(r["summary"], "ADAPTIVE"))
            sto.append(_gap_to_oracle(r["summary"], "STOCHASTIC"))
            sta.append(_gap_to_oracle(r["summary"], "STATIC_DRO"))
        out.append({"mislead": mp, "ADAPTIVE": np.mean(adv),
                    "STOCHASTIC": np.mean(sto), "STATIC_DRO": np.mean(sta)})
    return out


def fig_signal_quality(rows):
    x = [r["mislead"] * 100 for r in rows]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(x, [r["ADAPTIVE"] for r in rows], "-o", color="#1b4965", ms=4, label="ADAPTIVE (proposed)")
    ax.plot(x, [r["STOCHASTIC"] for r in rows], "-s", color="#5fa8d3", ms=4, label="STOCHASTIC")
    ax.plot(x, [r["STATIC_DRO"] for r in rows], "-^", color="#c44536", ms=4, label="STATIC-DRO")
    ax.set_xlabel("share of misleading-signal months (%)")
    ax.set_ylabel("mean gap to clairvoyant bound (%)")
    ax.set_title("Robustness to signal quality (5-seed mean)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(RES, "fig7_signal_quality.png"), dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# (C) Tail-risk analysis
# --------------------------------------------------------------------------- #
def tail_risk(seed: int = 7, alpha: float = 0.2):
    out = run_backtest(seed=seed)
    log = out["log"]
    pols = ["ORACLE", "ADAPTIVE", "REACTIVE", "STOCHASTIC", "DETERMIN", "STATIC_DRO"]
    rows = []
    for p in pols:
        costs = np.array([e["total_cost"] for e in log[p]])
        regs = [e["true_regime"] for e in log[p]]
        k = max(1, int(np.ceil(alpha * len(costs))))
        cvar = np.sort(costs)[-k:].mean()                 # mean of worst alpha fraction
        worst = costs.max()
        r5 = sum(c for c, rg in zip(costs, regs) if rg == "R5")
        rows.append({"policy": p, "worst_month": worst, "cvar": cvar, "r5_total": r5})
    return rows


# --------------------------------------------------------------------------- #
# (D) Radius-bound sensitivity heatmap
# --------------------------------------------------------------------------- #
def radius_heatmap(emins=(0.0, 0.01, 0.03, 0.05),
                   emaxs=(0.10, 0.14, 0.18, 0.24, 0.30)):
    Z = np.zeros((len(emins), len(emaxs)))
    for i, lo in enumerate(emins):
        for j, hi in enumerate(emaxs):
            hi_eff = max(hi, lo)
            r = run_backtest(seed=7, eps_min=lo, eps_max=hi_eff)
            Z[i, j] = r["summary"]["ADAPTIVE"]["total_cost"] / 1e6
    return emins, emaxs, Z


def fig_radius_heatmap(emins, emaxs, Z):
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    im = ax.imshow(Z, cmap="viridis_r", aspect="auto", origin="lower")
    ax.set_xticks(range(len(emaxs))); ax.set_xticklabels([f"{e:.2f}" for e in emaxs])
    ax.set_yticks(range(len(emins))); ax.set_yticklabels([f"{e:.2f}" for e in emins])
    ax.set_xlabel("$\\epsilon_{max}$ (radius under maximal ambiguity)")
    ax.set_ylabel("$\\epsilon_{min}$")
    best = np.unravel_index(np.argmin(Z), Z.shape)
    for i in range(len(emins)):
        for j in range(len(emaxs)):
            ax.text(j, i, f"{Z[i, j]:.2f}", ha="center", va="center",
                    color="white" if Z[i, j] > Z.mean() else "black", fontsize=8,
                    fontweight="bold" if (i, j) == best else "normal")
    ax.set_title("Adaptive-policy realized cost ($M) over radius bounds")
    fig.colorbar(im, ax=ax, label="total cost ($M)")
    fig.tight_layout(); fig.savefig(os.path.join(RES, "fig8_radius_heatmap.png"), dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# (E) Belief-model calibration
# --------------------------------------------------------------------------- #
def fig_calibration(seed: int = 7):
    out = run_backtest(seed=seed)
    y = out["test_true_idx"]; proba = out["test_proba"]
    pred = proba.argmax(axis=1)
    K = len(REGIMES)
    cm = np.zeros((K, K), dtype=int)
    for t, p in zip(y, pred):
        cm[t, p] += 1

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))
    im = ax1.imshow(cm, cmap="Blues", aspect="auto")
    ax1.set_xticks(range(K)); ax1.set_xticklabels(REGIMES)
    ax1.set_yticks(range(K)); ax1.set_yticklabels(REGIMES)
    ax1.set_xlabel("predicted regime"); ax1.set_ylabel("true regime")
    ax1.set_title("Out-of-sample confusion matrix")
    for i in range(K):
        for j in range(K):
            if cm[i, j]:
                ax1.text(j, i, cm[i, j], ha="center", va="center",
                         color="white" if cm[i, j] > cm.max() / 2 else "#333", fontsize=9)

    # reliability diagram on the top-class confidence (drop tiny-sample bins)
    conf = proba.max(axis=1)
    correct = (pred == y).astype(float)
    bins = np.linspace(conf.min() - 1e-9, conf.max() + 1e-9, 5)
    xs, ys, ns = [], [], []
    for b in range(len(bins) - 1):
        m = (conf >= bins[b]) & (conf < bins[b + 1])
        if m.sum() >= 3:
            xs.append(conf[m].mean()); ys.append(correct[m].mean()); ns.append(int(m.sum()))
    ax2.plot([0, 1], [0, 1], "--", color="#999", label="perfect calibration")
    ax2.plot(xs, ys, "-o", color="#1b4965", ms=5, label="empirical")
    for xi, yi, ni in zip(xs, ys, ns):
        ax2.annotate(f"n={ni}", (xi, yi), textcoords="offset points", xytext=(4, 6), fontsize=7)
    ax2.set_xlim(0.2, 0.9); ax2.set_ylim(0, 1)
    ax2.set_xlabel("predicted confidence"); ax2.set_ylabel("empirical accuracy")
    ax2.set_title("Reliability diagram")
    ax2.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(RES, "fig9_calibration.png"), dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# (F) Value of lead time
# --------------------------------------------------------------------------- #
def lead_time_value(grid=(0, 1, 2, 3)):
    out = []
    for lead in grid:
        adv = []
        for sd in SEEDS:
            r = run_backtest(seed=sd, lead_months=lead)
            adv.append(_gap_to_oracle(r["summary"], "ADAPTIVE"))
        out.append({"lead": lead, "ADAPTIVE_gap": float(np.mean(adv))})
    return out


if __name__ == "__main__":
    print("=== (A) Component ablation (seed 7) ===")
    rows, orc = ablation()
    for name, cost, rc, gap in rows:
        print(f"  {name:48s} cost={cost:10.0f} reconfigs={rc:2d} gap={gap:+.2f}%")

    print("\n=== (B) Robustness to signal quality (7-seed mean gap to oracle) ===")
    sq = signal_quality_sweep()
    for r in sq:
        print(f"  mislead={r['mislead']*100:4.0f}%  ADAPTIVE={r['ADAPTIVE']:+.2f}%  "
              f"STOCHASTIC={r['STOCHASTIC']:+.2f}%  STATIC={r['STATIC_DRO']:+.2f}%")
    fig_signal_quality(sq)

    print("\n=== (C) Tail-risk (seed 7) ===")
    for r in tail_risk():
        print(f"  {r['policy']:11s} worst_month={r['worst_month']:9.0f}  "
              f"CVaR20={r['cvar']:9.0f}  R5_total={r['r5_total']:10.0f}")

    print("\n=== (D) Radius-bound sensitivity ($M) ===")
    emins, emaxs, Z = radius_heatmap()
    print("   emax:", " ".join(f"{e:6.2f}" for e in emaxs))
    for i, lo in enumerate(emins):
        print(f"   emin={lo:.2f}:", " ".join(f"{Z[i,j]:6.3f}" for j in range(len(emaxs))))
    fig_radius_heatmap(emins, emaxs, Z)

    print("\n=== (E) Belief calibration figure ===")
    fig_calibration()
    print("  wrote fig9_calibration.png")

    print("\n=== (F) Value of lead time (7-seed mean ADAPTIVE gap) ===")
    for r in lead_time_value():
        print(f"  lead={r['lead']} month(s): gap={r['ADAPTIVE_gap']:+.2f}%")

    print("\nDone. New figures: fig7_signal_quality, fig8_radius_heatmap, fig9_calibration.")
