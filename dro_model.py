"""
dro_model.py
============
Two-stage distributionally robust supply-chain reconfiguration model.

First stage (here-and-now): which lanes are active (binary y_i) and the
reconfiguration moves relative to the incumbent configuration y0 (open_i,
close_i).  Second stage (recourse, after the tariff regime is revealed):
per-scenario sourcing flows x_{i,p,s} and demand shortfall short_{p,s}.

Ambiguity.  We use a *data-driven Wasserstein ambiguity set on the discrete
scenario simplex*.  Given a finite set of S tariff regimes with a nominal
(reference) probability vector phat and a ground metric d(s,s') between
regimes (Euclidean distance between their tariff vectors, see config.py),
the ambiguity set is

    U(eps) = { p in Delta_S : W_1(p, phat) <= eps },

where W_1 is the 1-Wasserstein distance induced by d.  The decision problem is

    min_{y,open,close, x>=0}  fixed(y) + switch(open,close)
                              + max_{p in U(eps)}  sum_s p_s * C_s(x)

with C_s(x) the realized cost in regime s.  The inner worst-case expectation
is a transportation LP; dualizing it (dual vars alpha_s' free, lambda>=0)
gives the single monolithic, tractable formulation

    min  fixed(y) + switch + sum_s' phat_s' * alpha_s' + eps * lambda
    s.t. C_s(x) - alpha_s' - lambda * d(s,s') <= 0     for all s, s'
         (network feasibility / linking / capacity / switching constraints)
         lambda >= 0,  alpha free,  y in {0,1},  open,close,x,short >= 0.

This is a mixed-integer *linear* program (binaries only in y).  Setting eps=0
recovers the sample-average (stochastic) program with recourse under phat;
increasing eps yields progressively more conservative, robust solutions.
The reformulation follows the discrete-Wasserstein-on-the-simplex duality
that underlies Mohajerin Esfahani & Kuhn (2018)-style data-driven DRO.

Solver: scipy.optimize.milp (HiGHS), so the repository has no commercial
solver dependency.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy import sparse

from config import Instance, regime_distance_matrix


@dataclass
class SolveResult:
    objective: float                 # full DRO objective (fixed+switch+worst-case exp cost)
    fixed_switch_cost: float         # first-stage cost component
    worstcase_expected_cost: float   # eps-robust expected recourse cost
    active: Dict[str, int]           # y_i
    opened: List[str]
    closed: List[str]
    flows: Dict[Tuple[str, str, str], float]   # (origin, product, regime) -> units
    shortfall: Dict[Tuple[str, str], float]    # (product, regime) -> units
    status: str


class DROReconfigurationModel:
    def __init__(self, inst: Instance):
        self.inst = inst
        self.I = inst.origins
        self.P = inst.products
        self.S = inst.regimes
        self.nI, self.nP, self.nS = len(self.I), len(self.P), len(self.S)
        self.D = regime_distance_matrix()  # nS x nS ground metric
        self._build_index()

    # ------------------------------------------------------------------ #
    # Variable indexing
    # ------------------------------------------------------------------ #
    def _build_index(self):
        idx = {}
        c = 0
        for i in self.I:
            idx[("y", i)] = c; c += 1
        for i in self.I:
            idx[("open", i)] = c; c += 1
        for i in self.I:
            idx[("close", i)] = c; c += 1
        for i in self.I:
            for p in self.P:
                for s in self.S:
                    idx[("x", i, p, s)] = c; c += 1
        for p in self.P:
            for s in self.S:
                idx[("short", p, s)] = c; c += 1
        for s in self.S:               # dual alpha per "target" regime s'
            idx[("alpha", s)] = c; c += 1
        idx[("lam",)] = c; c += 1
        self.idx = idx
        self.nvar = c

    # ------------------------------------------------------------------ #
    # Build & solve
    # ------------------------------------------------------------------ #
    def solve(self,
              phat: np.ndarray,
              eps: float,
              y0: Optional[Dict[str, int]] = None,
              horizon: float = 1.0) -> SolveResult:
        """Solve the DRO reconfiguration model.

        `horizon` (H >= 1) is the receding-horizon amortization factor: the
        one-time switching cost is paid once, while the (worst-case expected)
        per-period operating cost is incurred for H periods that the decision
        maker expects the believed regime distribution to persist. This makes
        reconfiguration a genuine real-option trade-off rather than a myopic
        single-period decision.
        """
        inst, I, P, S = self.inst, self.I, self.P, self.S
        idx, nvar = self.idx, self.nvar
        phat = np.asarray(phat, dtype=float)
        assert abs(phat.sum() - 1.0) < 1e-6, "phat must be a probability vector"
        if y0 is None:
            y0 = {i: 0 for i in I}

        # ---- objective ----
        c = np.zeros(nvar)
        for i in I:
            c[idx[("y", i)]] = inst.fixed_active[i] * horizon   # operating cost over H
            c[idx[("open", i)]] = inst.open_cost[i]             # one-time
            c[idx[("close", i)]] = inst.close_cost[i]           # one-time
        for k, s in enumerate(S):
            c[idx[("alpha", s)]] = phat[k] * horizon            # operating cost over H
        c[idx[("lam",)]] = eps * horizon

        rows, cols, vals = [], [], []
        lb_list, ub_list = [], []
        r = 0

        def add(coeffs: Dict[int, float], lo: float, hi: float):
            nonlocal r
            for j, v in coeffs.items():
                rows.append(r); cols.append(j); vals.append(v)
            lb_list.append(lo); ub_list.append(hi)
            r += 1

        BIG = {p: inst.demand[p] for p in P}

        # (1) demand satisfaction: sum_i x_{i,p,s} + short_{p,s} = D_p
        for p in P:
            for s in S:
                co = {idx[("x", i, p, s)]: 1.0 for i in I}
                co[idx[("short", p, s)]] = 1.0
                add(co, inst.demand[p], inst.demand[p])

        # (2) linking: x_{i,p,s} - D_p * y_i <= 0
        for i in I:
            for p in P:
                for s in S:
                    add({idx[("x", i, p, s)]: 1.0, idx[("y", i)]: -BIG[p]},
                        -np.inf, 0.0)

        # (3) capacity: sum_p x_{i,p,s} <= Cap_i
        for i in I:
            for s in S:
                co = {idx[("x", i, p, s)]: 1.0 for p in P}
                add(co, -np.inf, inst.capacity[i])

        # (4) switching: open_i - y_i >= -y0_i ; close_i + y_i >= y0_i
        for i in I:
            add({idx[("open", i)]: 1.0, idx[("y", i)]: -1.0}, -float(y0[i]), np.inf)
            add({idx[("close", i)]: 1.0, idx[("y", i)]: 1.0}, float(y0[i]), np.inf)

        # (5) DRO dual: C_s(x) - alpha_{s'} - lam*d(s,s') <= 0  for all s, s'
        #     C_s = sum_{i,p} landed_{i,p,s} x_{i,p,s} + penalty * sum_p short_{p,s}
        for a, s in enumerate(S):           # scenario s whose cost is bounded
            for b, sp in enumerate(S):      # target regime s' supplying alpha
                co = {}
                for i in I:
                    for p in P:
                        co[idx[("x", i, p, s)]] = inst.landed_cost(i, p, s)
                for p in P:
                    co[idx[("short", p, s)]] = inst.shortfall_penalty
                co[idx[("alpha", sp)]] = -1.0
                co[idx[("lam",)]] = -self.D[a][b]
                add(co, -np.inf, 0.0)

        A = sparse.csr_matrix((vals, (rows, cols)), shape=(r, nvar))
        constraints = LinearConstraint(A, np.array(lb_list), np.array(ub_list))

        # ---- bounds & integrality ----
        lb = np.zeros(nvar)
        ub = np.full(nvar, np.inf)
        integ = np.zeros(nvar)
        for i in I:
            ub[idx[("y", i)]] = 1.0
            integ[idx[("y", i)]] = 1            # binary
        for s in S:                              # alpha free
            lb[idx[("alpha", s)]] = -np.inf
        # lam >= 0 (default), open/close/x/short >= 0 (default)
        bounds = Bounds(lb, ub)

        res = milp(c=c, constraints=constraints, integrality=integ, bounds=bounds,
                   options={"presolve": True, "time_limit": 60})

        if not res.success or res.x is None:
            return SolveResult(np.inf, np.inf, np.inf, {}, [], [], {}, {},
                               status=res.message)

        x = res.x
        active = {i: int(round(x[idx[("y", i)]])) for i in I}
        opened = [i for i in I if x[idx[("open", i)]] > 0.5]
        closed = [i for i in I if x[idx[("close", i)]] > 0.5]
        flows = {(i, p, s): x[idx[("x", i, p, s)]]
                 for i in I for p in P for s in S
                 if x[idx[("x", i, p, s)]] > 1e-6}
        short = {(p, s): x[idx[("short", p, s)]]
                 for p in P for s in S if x[idx[("short", p, s)]] > 1e-6}

        fixed_switch = sum(inst.fixed_active[i] * active[i] for i in I) * horizon
        fixed_switch += sum(inst.open_cost[i] for i in opened)
        fixed_switch += sum(inst.close_cost[i] for i in closed)
        wc_exp = res.fun - fixed_switch

        return SolveResult(res.fun, fixed_switch, wc_exp, active, opened, closed,
                           flows, short, status="optimal")

    # ------------------------------------------------------------------ #
    # Evaluate a FIXED first-stage config against a *realized* regime.
    # Used by the backtest to compute realized cost given the true regime.
    # ------------------------------------------------------------------ #
    def evaluate_config(self, active: Dict[str, int], realized_regime: str,
                        y0: Optional[Dict[str, int]] = None) -> Dict[str, float]:
        """Given which lanes are open, solve the cheapest feasible sourcing
        for the realized regime and return realized cost components."""
        inst, I, P = self.inst, self.I, self.P
        s = realized_regime
        if y0 is None:
            y0 = {i: 0 for i in I}

        # small LP: minimize landed + shortfall over flows, lanes restricted to active
        var = {}
        c = 0
        for i in I:
            for p in P:
                var[("x", i, p)] = c; c += 1
        for p in P:
            var[("short", p)] = c; c += 1
        n = c
        cost = np.zeros(n)
        for i in I:
            for p in P:
                cost[var[("x", i, p)]] = inst.landed_cost(i, p, s)
        for p in P:
            cost[var[("short", p)]] = inst.shortfall_penalty

        rows, cols, vals, lo, hi = [], [], [], [], []
        rr = 0
        def add(co, l, h):
            nonlocal rr
            for j, v in co.items():
                rows.append(rr); cols.append(j); vals.append(v)
            lo.append(l); hi.append(h); rr += 1
        for p in P:
            co = {var[("x", i, p)]: 1.0 for i in I}
            co[var[("short", p)]] = 1.0
            add(co, inst.demand[p], inst.demand[p])           # demand
        for i in I:
            for p in P:
                if active[i] == 0:
                    add({var[("x", i, p)]: 1.0}, 0.0, 0.0)     # closed lane => 0
        for i in I:
            co = {var[("x", i, p)]: 1.0 for p in P}
            add(co, -np.inf, inst.capacity[i])                 # capacity
        A = sparse.csr_matrix((vals, (rows, cols)), shape=(rr, n))
        res = milp(c=cost, constraints=LinearConstraint(A, np.array(lo), np.array(hi)),
                   integrality=np.zeros(n), bounds=Bounds(np.zeros(n), np.full(n, np.inf)))
        sourcing_cost = res.fun if res.success else np.inf

        fixed = sum(inst.fixed_active[i] * active[i] for i in I)
        opened = [i for i in I if active[i] == 1 and y0[i] == 0]
        closed = [i for i in I if active[i] == 0 and y0[i] == 1]
        switch = sum(inst.open_cost[i] for i in opened) + sum(inst.close_cost[i] for i in closed)
        short_units = 0.0
        if res.success:
            short_units = sum(res.x[var[("short", p)]] for p in P)
        served = sum(inst.demand[p] for p in P) - short_units
        service = served / sum(inst.demand[p] for p in P)

        return {
            "sourcing_cost": sourcing_cost,
            "fixed_cost": fixed,
            "switch_cost": switch,
            "total_cost": sourcing_cost + fixed + switch,
            "shortfall_units": short_units,
            "service_level": service,
            "opened": opened,
            "closed": closed,
        }


if __name__ == "__main__":
    inst = Instance()
    m = DROReconfigurationModel(inst)
    nS = len(inst.regimes)
    phat = np.ones(nS) / nS

    print("=== Effect of Wasserstein radius eps on the DRO solution ===")
    print(f"{'eps':>6} | {'objective':>11} | {'fixed+switch':>12} | "
          f"{'wc_exp_cost':>11} | active lanes")
    for eps in [0.0, 0.02, 0.05, 0.10, 0.20]:
        r = m.solve(phat, eps)
        lanes = ",".join(i for i in inst.origins if r.active[i] == 1)
        print(f"{eps:6.2f} | {r.objective:11.1f} | {r.fixed_switch_cost:12.1f} | "
              f"{r.worstcase_expected_cost:11.1f} | {lanes}")
