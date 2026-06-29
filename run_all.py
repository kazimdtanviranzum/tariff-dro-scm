"""
run_all.py — reproduce every numerical result and figure in the paper.

Usage:
    pip install -r requirements.txt
    python run_all.py

This runs (in order): the belief-model out-of-sample evaluation, the rolling-
horizon policy backtest (single seed + multi-seed stability), the value-of-
information / price-of-robustness / materiality experiments, and the figure
generation. Results are written to results/ (results_summary.json and PNGs).

All data are synthetic and generated from fixed seeds; see src/config.py for the
data-provenance statement. Replace the parameter dictionaries in src/config.py
and the signal generator in src/data_generation.py (and wire a real LLM via the
interface in src/nlp_belief.py) to run the framework on real firm data.
"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from config import Instance                      # noqa: E402
from dro_model import DROReconfigurationModel    # noqa: E402
from backtest import run_backtest, onehot, REGIME_IDX  # noqa: E402
from experiments import value_metrics, epsilon_sweep, materiality_sweep  # noqa: E402

RESULTS = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS, exist_ok=True)


def main():
    print("=" * 70)
    print("Reproducing all results for the AI-augmented DRO tariff study")
    print("=" * 70)

    # 1) main backtest (seed 7)
    out = run_backtest(seed=7)
    pols = ["ORACLE", "ADAPTIVE", "REACTIVE", "STOCHASTIC", "DETERMIN", "STATIC_DRO"]
    print("\n[1] Out-of-sample backtest (seed 7, %d months)" % out["n_months"])
    print("    belief OOS: acc=%.3f log-loss=%.3f"
          % (out["belief_metrics"]["accuracy"], out["belief_metrics"]["log_loss"]))
    orc = out["summary"]["ORACLE"]["total_cost"]
    for p in pols:
        s = out["summary"][p]
        print("    %-11s total=%10.0f switch=%8.0f reconfigs=%2d  gap_to_oracle=%+.2f%%"
              % (p, s["total_cost"], s["total_switch_cost"], s["n_reconfigurations"],
                 (s["total_cost"] / orc - 1) * 100))

    # 2) multi-seed stability
    print("\n[2] Multi-seed stability (mean gap to ORACLE)")
    seeds = [7, 11, 13, 21, 42, 101, 202]
    gaps = {p: [] for p in pols}
    recs = {p: [] for p in pols}
    for sd in seeds:
        o = run_backtest(seed=sd)
        base = o["summary"]["ORACLE"]["total_cost"]
        for p in pols:
            gaps[p].append((o["summary"][p]["total_cost"] / base - 1) * 100)
            recs[p].append(o["summary"][p]["n_reconfigurations"])
    for p in pols:
        print("    %-11s mean_gap=%+.2f%% (sd %.2f)  mean_reconfigs=%.1f"
              % (p, np.mean(gaps[p]), np.std(gaps[p]), np.mean(recs[p])))

    # 3) experiments
    inst = Instance()
    model = DROReconfigurationModel(inst)
    y0 = model.solve(onehot(REGIME_IDX["R2"]), eps=0.0).active
    phat = np.array([0.03, 0.03, 0.10, 0.10, 0.40, 0.34]); phat /= phat.sum()
    vm = value_metrics(phat, y0)
    print("\n[3] Value of information / price of robustness")
    print("    EVPI=%.0f  VSS=%.0f" % (vm["EVPI"], vm["VSS"]))
    es = epsilon_sweep(phat, y0)
    print("    eps-sweep (eps, objective, worst-case, config):")
    for r_ in es:
        print("      %.2f  %10.0f  %10.0f  %s"
              % (r_["eps"], r_["objective"], r_["worstcase_expected_cost"], r_["config"]))
    print("    materiality sweep (threshold, total, switch, reconfigs):")
    for r_ in materiality_sweep():
        print("      %8.0f  %10.0f  %8.0f  %d"
              % (r_["materiality"], r_["total_cost"], r_["switch_cost"], r_["n_reconfigurations"]))

    # 4) figures + assets
    print("\n[4] Generating figures and assets ...")
    import figures      # noqa: F401  (its __main__ guard won't run on import)
    import importlib
    fg = importlib.import_module("figures")
    from data_generation import build_testbed
    tb = build_testbed(seed=7)
    fg.fig1_tariff_path(tb); fg.fig2_belief_radius(tb)
    fg.fig3_cumulative_cost(out); fg.fig4_policy_bars(out)
    fg.fig5_price_robustness(); fg.fig6_materiality()
    import make_assets   # noqa: F401  (renders framework + equations on import)

    # 5) dump summary json
    summary = {
        "n_backtest_months": out["n_months"],
        "belief": {"accuracy": out["belief_metrics"]["accuracy"],
                   "log_loss": out["belief_metrics"]["log_loss"],
                   "eps_static": out["eps_static"]},
        "main_table_seed7": {p: out["summary"][p] for p in pols},
        "multiseed_mean_gap_to_oracle_pct": {p: float(np.mean(gaps[p])) for p in pols},
        "value_metrics": vm,
    }
    with open(os.path.join(RESULTS, "results_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print("\nDone. See results/ for results_summary.json and all PNG figures.")


if __name__ == "__main__":
    main()
