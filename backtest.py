"""
backtest.py
===========
Rolling-horizon out-of-sample backtest implementing the integration of Module 1
(belief updating) and Module 2 (DRO reconfiguration), and comparing the proposed
ADAPTIVE-DRO policy against the benchmarks named in the proposal's RQ4:

    ADAPTIVE   : DRO with (phat_t, eps_t) from the belief model each month  [proposed]
    STATIC_DRO : DRO with a fixed historical reference dist & fixed radius
    STOCHASTIC : expected-cost recourse (eps = 0) using the belief center
    DETERMIN   : deterministic point forecast (modal regime), re-solved monthly
    REACTIVE   : no anticipation; reconfigures one period AFTER a change is realized
    ORACLE     : perfect foresight (true regime known) -- lower bound for EVPI

Protocol (no look-ahead): the belief model is trained ONLY on the historical
block (months < SPLIT); the backtest runs forward over months >= SPLIT. Each
month a policy picks a first-stage configuration given the incumbent (so it pays
real switching costs); then the TRUE regime is revealed and the realized cost is
tallied with `evaluate_config`. The incumbent rolls forward.
"""

from __future__ import annotations
from typing import Dict, List
import numpy as np
import pandas as pd

from config import Instance, REGIMES
from data_generation import build_testbed
from dro_model import DROReconfigurationModel
from nlp_belief import BeliefModel

REGIME_IDX = {r: i for i, r in enumerate(REGIMES)}


def onehot(regime_idx: int) -> np.ndarray:
    v = np.zeros(len(REGIMES)); v[regime_idx] = 1.0; return v


def _switch_cost(inst: Instance, old: Dict[str, int], new: Dict[str, int]) -> float:
    c = 0.0
    for i in inst.origins:
        if new[i] == 1 and old[i] == 0:
            c += inst.open_cost[i]
        if new[i] == 0 and old[i] == 1:
            c += inst.close_cost[i]
    return c


def _feasible_configs(inst: Instance) -> List[Dict[str, int]]:
    """All lane subsets whose joint capacity can cover total demand."""
    import itertools
    total_demand = sum(inst.demand.values())
    out = []
    for r in range(1, len(inst.origins) + 1):
        for combo in itertools.combinations(inst.origins, r):
            if sum(inst.capacity[i] for i in combo) >= total_demand:
                out.append({i: (1 if i in combo else 0) for i in inst.origins})
    return out


def _clairvoyant_oracle(model: DROReconfigurationModel, inst: Instance,
                        regimes_true: List[str], start_cfg: Dict[str, int]) -> dict:
    """Exact clairvoyant lower bound: the minimum realized (operating+switching)
    cost achievable by ANY causal policy, obtained by dynamic programming over
    the realized regime sequence with full hindsight. This is a genuine lower
    bound -- no causal policy can beat it -- so it bounds the price of imperfect
    information for every benchmark."""
    configs = _feasible_configs(inst)
    nC, T = len(configs), len(regimes_true)
    # operating cost (sourcing+fixed) of each config under each realized regime
    op = np.zeros((nC, T))
    for c, cfg in enumerate(configs):
        per_regime = {}
        for t, s in enumerate(regimes_true):
            if s not in per_regime:
                r = model.evaluate_config(cfg, s)
                per_regime[s] = r["sourcing_cost"] + r["fixed_cost"]
            op[c, t] = per_regime[s]
    sw = np.array([[_switch_cost(inst, configs[a], configs[b])
                    for b in range(nC)] for a in range(nC)])
    start_sw = np.array([_switch_cost(inst, start_cfg, configs[b]) for b in range(nC)])

    dp = start_sw + op[:, 0]
    back = [[-1] * nC for _ in range(T)]
    for t in range(1, T):
        prev = dp
        dp = np.empty(nC)
        for b in range(nC):
            costs = prev + sw[:, b]
            a = int(np.argmin(costs))
            back[t][b] = a
            dp[b] = costs[a] + op[b, t]
    end = int(np.argmin(dp))
    # reconstruct path
    path = [0] * T
    path[T - 1] = end
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t][path[t]]
    log = []
    prev_cfg = start_cfg
    for t in range(T):
        cfg = configs[path[t]]
        r = model.evaluate_config(cfg, regimes_true[t], y0=prev_cfg)
        log.append({
            "date": None, "true_regime": regimes_true[t],
            "total_cost": r["total_cost"], "sourcing_cost": r["sourcing_cost"],
            "switch_cost": r["switch_cost"], "service_level": r["service_level"],
            "reconfigured": int(cfg != prev_cfg),
            "config": "".join(i for i in inst.origins if cfg[i] == 1),
        })
        prev_cfg = cfg
    return {"log": log}


def run_backtest(seed: int = 7, split: int = 60, eps_static: float = None,
                 materiality: float = 0.0, horizon: float = 8.0,
                 eps_min: float = 0.01, eps_max: float = 0.18,
                 signal_sd: float = None, mislead_prob: float = None,
                 lead_months: int = None, verbose: bool = False) -> dict:
    inst = Instance()
    model = DROReconfigurationModel(inst)
    tb = build_testbed(seed=seed, signal_sd=signal_sd,
                       mislead_prob=mislead_prob, lead_months=lead_months)
    T = len(tb.dates)

    # train belief model on historical block only
    bm = BeliefModel(eps_min=eps_min, eps_max=eps_max).fit(
        tb.signals[:split], tb.next_regime_idx[:split])
    belief_metrics = bm.evaluate(tb.signals[split:], tb.next_regime_idx[split:])

    # static-DRO reference: empirical regime frequency over the historical block
    hist_counts = np.bincount(tb.regime_idx[:split], minlength=len(REGIMES)).astype(float)
    phat_hist = hist_counts / hist_counts.sum()
    if eps_static is None:                       # calibrate radius in-sample (no look-ahead)
        eps_static = float(np.median([bm.predict_belief(tb.signals[t]).eps
                                      for t in range(split)]))

    # common starting incumbent: config optimal for the plateau regime R2
    start_cfg = model.solve(onehot(REGIME_IDX["R2"]), eps=0.0).active
    policies = ["ADAPTIVE", "STATIC_DRO", "STOCHASTIC", "DETERMIN", "REACTIVE"]
    incumbent = {pol: dict(start_cfg) for pol in policies}
    log = {pol: [] for pol in policies}

    for t in range(split, T):
        true_idx = tb.regime_idx[t]
        true_regime = REGIMES[true_idx]
        belief = bm.predict_belief(tb.signals[t])

        cfgs = {}
        # --- proposed adaptive DRO -----------------------------------------
        cfgs["ADAPTIVE"] = model.solve(belief.phat, belief.eps,
                                       y0=incumbent["ADAPTIVE"], horizon=horizon).active
        # --- static DRO (fixed reference + radius) -------------------------
        cfgs["STATIC_DRO"] = model.solve(phat_hist, eps_static,
                                         y0=incumbent["STATIC_DRO"], horizon=horizon).active
        # --- stochastic (expected cost, no robustness) ---------------------
        cfgs["STOCHASTIC"] = model.solve(belief.phat, 0.0,
                                         y0=incumbent["STOCHASTIC"], horizon=horizon).active
        # --- deterministic point forecast (modal regime) ------------------
        cfgs["DETERMIN"] = model.solve(onehot(int(belief.phat.argmax())), 0.0,
                                       y0=incumbent["DETERMIN"], horizon=horizon).active
        # --- reactive: optimal for the PREVIOUS realized regime (lagged) ---
        prev_idx = tb.regime_idx[t - 1]
        cfgs["REACTIVE"] = model.solve(onehot(prev_idx), 0.0,
                                       y0=incumbent["REACTIVE"], horizon=horizon).active

        for pol in policies:
            new_cfg = cfgs[pol]
            # materiality filter: ignore tiny reconfigurations to curb churn
            if materiality > 0 and pol in ("ADAPTIVE",):
                if _config_change_cost(inst, incumbent[pol], new_cfg) < materiality:
                    new_cfg = incumbent[pol]
            res = model.evaluate_config(new_cfg, true_regime, y0=incumbent[pol])
            reconfigured = int(new_cfg != incumbent[pol])
            log[pol].append({
                "date": tb.dates[t], "true_regime": true_regime,
                "total_cost": res["total_cost"], "sourcing_cost": res["sourcing_cost"],
                "switch_cost": res["switch_cost"], "service_level": res["service_level"],
                "reconfigured": reconfigured,
                "config": "".join(i for i in inst.origins if new_cfg[i] == 1),
            })
            incumbent[pol] = new_cfg

    # clairvoyant lower bound (exact DP over the realized regime sequence)
    regimes_true = [REGIMES[tb.regime_idx[t]] for t in range(split, T)]
    orc = _clairvoyant_oracle(model, inst, regimes_true, start_cfg)
    for e, d in zip(orc["log"], tb.dates[split:]):
        e["date"] = d
    log["ORACLE"] = orc["log"]
    policies = policies + ["ORACLE"]

    # aggregate
    summary = {}
    for pol in policies:
        df = pd.DataFrame(log[pol])
        summary[pol] = {
            "total_cost": df["total_cost"].sum(),
            "mean_monthly_cost": df["total_cost"].mean(),
            "total_switch_cost": df["switch_cost"].sum(),
            "n_reconfigurations": int(df["reconfigured"].sum()),
            "mean_service_level": df["service_level"].mean(),
            "min_service_level": df["service_level"].min(),
        }
    return {"summary": summary, "log": log, "belief_metrics": belief_metrics,
            "eps_static": eps_static, "phat_hist": phat_hist,
            "n_months": T - split, "dates": tb.dates[split:],
            "test_true_idx": tb.regime_idx[split:],
            "test_proba": np.vstack([bm._aligned_proba(tb.signals[t]) for t in range(split, T)])}


def _config_change_cost(inst: Instance, old: Dict[str, int], new: Dict[str, int]) -> float:
    c = 0.0
    for i in inst.origins:
        if new[i] == 1 and old[i] == 0:
            c += inst.open_cost[i]
        if new[i] == 0 and old[i] == 1:
            c += inst.close_cost[i]
    return c


if __name__ == "__main__":
    out = run_backtest()
    print(f"Backtest over {out['n_months']} months "
          f"({out['dates'][0]} .. {out['dates'][-1]})")
    print(f"Belief model OOS: acc={out['belief_metrics']['accuracy']:.3f}, "
          f"log-loss={out['belief_metrics']['log_loss']:.3f}, "
          f"eps_static={out['eps_static']:.3f}\n")
    rows = []
    for pol, s in out["summary"].items():
        rows.append([pol, s["total_cost"], s["mean_monthly_cost"],
                     s["total_switch_cost"], s["n_reconfigurations"],
                     s["mean_service_level"]])
    df = pd.DataFrame(rows, columns=["policy", "total_cost", "mean_monthly",
                                     "switch_cost", "reconfigs", "service"])
    df = df.sort_values("total_cost").reset_index(drop=True)
    adaptive = df.set_index("policy").loc["ADAPTIVE", "total_cost"]
    df["vs_adaptive_%"] = (df["total_cost"] / adaptive - 1.0) * 100.0
    pd.set_option("display.float_format", lambda v: f"{v:,.1f}")
    print(df.to_string(index=False))
