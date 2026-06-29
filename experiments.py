"""
experiments.py
==============
Auxiliary computational experiments that quantify the *value of information*
and the *price of robustness* in the proposed framework, and that probe the
responsiveness-vs-stability trade-off (RQ3).  All quantities are computed with
the same DRO engine used in the backtest, so the numbers in the paper's
results tables are reproducible from a single command:

    python experiments.py

Produces (printed, and returned by the functions for figures.py):
  * Stochastic-programming value metrics on a representative instance:
        EVPI = RP - WS   (expected value of perfect information)
        VSS  = EEV - RP   (value of the stochastic solution)
  * Price of robustness: DRO objective and worst-case expected recourse cost
    as the Wasserstein radius epsilon grows.
  * Materiality sweep: total cost, switching cost and number of
    reconfigurations of the ADAPTIVE policy as the materiality threshold (a
    minimum-move filter that suppresses economically trivial reconfigurations)
    increases -- the explicit responsiveness/stability lever of RQ3.
"""

from __future__ import annotations
import itertools
from typing import Dict, List
import numpy as np

from config import Instance, REGIMES
from dro_model import DROReconfigurationModel
from backtest import run_backtest, onehot, _switch_cost, _feasible_configs, REGIME_IDX


# --------------------------------------------------------------------------- #
# Value-of-information metrics on a representative single-period instance
# --------------------------------------------------------------------------- #
def value_metrics(phat: np.ndarray, y0: Dict[str, int]) -> dict:
    inst = Instance()
    model = DROReconfigurationModel(inst)
    configs = _feasible_configs(inst)
    phat = np.asarray(phat, float)

    def op(cfg, s):
        r = model.evaluate_config(cfg, s)
        return r["sourcing_cost"] + r["fixed_cost"]

    # RP: here-and-now stochastic recourse (one config for all scenarios, eps=0)
    rp = model.solve(phat, 0.0, y0=y0, horizon=1.0).objective

    # WS: wait-and-see -- config may depend on the realised regime
    ws = 0.0
    for k, s in enumerate(REGIMES):
        best = min(_switch_cost(inst, y0, cfg) + op(cfg, s) for cfg in configs)
        ws += phat[k] * best

    # EEV: expected cost of the expected-value (modal-regime) configuration
    modal = REGIMES[int(phat.argmax())]
    modal_cfg = min(configs, key=lambda cfg: _switch_cost(inst, y0, cfg) + op(cfg, modal))
    eev = _switch_cost(inst, y0, modal_cfg) + sum(phat[k] * op(modal_cfg, s)
                                                  for k, s in enumerate(REGIMES))
    return {"RP": rp, "WS": ws, "EEV": eev,
            "EVPI": rp - ws, "VSS": eev - rp}


# --------------------------------------------------------------------------- #
# Price of robustness: sweep the Wasserstein radius
# --------------------------------------------------------------------------- #
def epsilon_sweep(phat: np.ndarray, y0: Dict[str, int],
                  eps_grid: List[float] = None) -> List[dict]:
    if eps_grid is None:
        eps_grid = [0.0, 0.02, 0.05, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30]
    inst = Instance()
    model = DROReconfigurationModel(inst)
    rows = []
    for eps in eps_grid:
        r = model.solve(np.asarray(phat, float), eps, y0=y0, horizon=1.0)
        rows.append({"eps": eps, "objective": r.objective,
                     "worstcase_expected_cost": r.worstcase_expected_cost,
                     "config": "".join(i for i in inst.origins if r.active[i] == 1)})
    return rows


# --------------------------------------------------------------------------- #
# Responsiveness vs stability: materiality threshold sweep on the backtest
# --------------------------------------------------------------------------- #
def materiality_sweep(seed: int = 7,
                      grid: List[float] = None) -> List[dict]:
    if grid is None:
        grid = [0.0, 2000.0, 5000.0, 9000.0, 14000.0, 20000.0]
    rows = []
    for m in grid:
        out = run_backtest(seed=seed, materiality=m)
        s = out["summary"]["ADAPTIVE"]
        rows.append({"materiality": m, "total_cost": s["total_cost"],
                     "switch_cost": s["total_switch_cost"],
                     "n_reconfigurations": s["n_reconfigurations"],
                     "mean_service": s["mean_service_level"]})
    return rows


if __name__ == "__main__":
    inst = Instance()
    model = DROReconfigurationModel(inst)
    # representative incumbent = config optimal for the R2 plateau
    y0 = model.solve(onehot(REGIME_IDX["R2"]), eps=0.0).active
    y0name = "".join(i for i in inst.origins if y0[i] == 1)

    # a representative "uncertain" belief: bimodal between an easing regime
    # (R4, which favours the cheap Asian bloc) and a severe-escalation regime
    # (R5, which forces nearshoring) -- the situation in which committing to the
    # single most-likely regime is most dangerous.
    phat = np.array([0.03, 0.03, 0.10, 0.10, 0.40, 0.34])   # R0..R5
    phat = phat / phat.sum()

    print(f"Representative incumbent config: {y0name}")
    print(f"Representative belief phat (R0..R5): "
          f"{np.array2string(phat, precision=2)}\n")

    vm = value_metrics(phat, y0)
    print("=== Value-of-information metrics (single period, USD) ===")
    print(f"  WS  (wait-and-see, perfect info) : {vm['WS']:,.0f}")
    print(f"  RP  (here-and-now stochastic)    : {vm['RP']:,.0f}")
    print(f"  EEV (expected-value solution)    : {vm['EEV']:,.0f}")
    print(f"  EVPI = RP - WS                   : {vm['EVPI']:,.0f}")
    print(f"  VSS  = EEV - RP                  : {vm['VSS']:,.0f}\n")

    print("=== Price of robustness: Wasserstein-radius sweep ===")
    print(f"{'eps':>6} | {'objective':>12} | {'wc_exp_cost':>12} | config")
    for r in epsilon_sweep(phat, y0):
        print(f"{r['eps']:6.2f} | {r['objective']:12,.0f} | "
              f"{r['worstcase_expected_cost']:12,.0f} | {r['config']}")
    print()

    print("=== Responsiveness vs stability: materiality-threshold sweep ===")
    print(f"{'materiality':>11} | {'total_cost':>12} | {'switch_cost':>11} | "
          f"{'reconfigs':>9} | {'service':>7}")
    for r in materiality_sweep():
        print(f"{r['materiality']:11,.0f} | {r['total_cost']:12,.0f} | "
              f"{r['switch_cost']:11,.0f} | {r['n_reconfigurations']:9d} | "
              f"{r['mean_service']:7.3f}")
