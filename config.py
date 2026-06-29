"""
config.py
=========
Network, cost, and tariff-regime parameters for the electronics-sourcing
case study used in:

    "AI-Augmented Distributionally Robust Optimization for Global Supply
     Chain Reconfiguration under Tariff Uncertainty"

IMPORTANT (data provenance / research integrity)
-------------------------------------------------
All numerical parameters below are SYNTHETIC. They are *calibrated* so that
the relative ordering of unit costs, transport costs and tariff magnitudes is
consistent with publicly reported facts about U.S. import tariffs on Chinese
electronics components since 2018 (e.g., Section 301 tranches moving tariff
rates from ~0% toward 25% and, in stress scenarios, higher). They are NOT the
proprietary data of any firm and must not be presented as such. To reproduce
the paper's qualitative findings on real data, replace the dictionaries below
with firm/lane-specific figures and replace `data_generation.py` with a real
tariff time series + a real LLM signal pipeline (see nlp_belief.py docstring).

Units: monetary values are in USD per unit unless noted; demand in units.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

# ----------------------------------------------------------------------------
# Sets
# ----------------------------------------------------------------------------
ORIGINS: List[str] = ["CN", "VN", "MX", "US"]      # sourcing lanes / countries
PRODUCTS: List[str] = ["IC", "PCB", "PASSIVE"]      # component families

# ----------------------------------------------------------------------------
# Demand (per planning period, here-and-now deterministic)
# ----------------------------------------------------------------------------
DEMAND: Dict[str, float] = {"IC": 1000.0, "PCB": 1000.0, "PASSIVE": 1000.0}

# ----------------------------------------------------------------------------
# Base (ex-works) unit cost by (origin, product), USD/unit.
# Two blocs: Asia (CN, VN) is the low-cost benchmark; Nearshore (MX, US) carries
# a structural ex-works premium (~30%) and is only attractive once tariffs bite.
# Product values are kept on a comparable scale so that ad-valorem tariffs bite
# every component family (no "cheap-component" routing loophole).
# ----------------------------------------------------------------------------
BASE_COST: Dict[Tuple[str, str], float] = {
    ("CN", "IC"): 40.0, ("CN", "PCB"): 30.0, ("CN", "PASSIVE"): 20.0,
    ("VN", "IC"): 42.0, ("VN", "PCB"): 32.0, ("VN", "PASSIVE"): 21.0,
    ("MX", "IC"): 52.0, ("MX", "PCB"): 39.0, ("MX", "PASSIVE"): 26.0,
    ("US", "IC"): 56.0, ("US", "PCB"): 42.0, ("US", "PASSIVE"): 28.0,
}

# Per-unit transport + logistics cost to the U.S. assembly site, USD/unit.
TRANSPORT: Dict[str, float] = {"CN": 2.50, "VN": 2.60, "MX": 0.80, "US": 0.20}

# Per-period fixed cost of keeping a lane qualified/active (USD, scaled).
FIXED_ACTIVE: Dict[str, float] = {"CN": 1400.0, "VN": 1400.0, "MX": 1600.0, "US": 1800.0}

# Reconfiguration (switching) costs, USD.
OPEN_COST: Dict[str, float] = {"CN": 6000.0, "VN": 6000.0, "MX": 9000.0, "US": 10000.0}
CLOSE_COST: Dict[str, float] = {"CN": 4000.0, "VN": 4000.0, "MX": 3500.0, "US": 3000.0}

# Lane capacity (max units across all products this lane can supply per period).
# No single lane covers demand (3000); each two-lane bloc (CN+VN or MX+US) can,
# but a single lane caps at 1700 so a mixed config must route real volume -- and
# hence real tariff exposure -- through whichever lanes are open.
CAPACITY: Dict[str, float] = {"CN": 1700.0, "VN": 1700.0, "MX": 1700.0, "US": 1700.0}

# Penalty for unmet demand (expedite / lost margin), USD/unit.
SHORTFALL_PENALTY: float = 240.0

# ----------------------------------------------------------------------------
# Tariff regimes (joint ad-valorem tariff vectors over lanes).
#   R0 free-trade baseline; R1 first China tranche; R2 ~25% China + light VN;
#   R3 broad Asia escalation; R4 partial de-escalation; R5 severe broad
#   escalation (2025-26 stress: very high China + high Vietnam).
# ----------------------------------------------------------------------------
REGIMES: List[str] = ["R0", "R1", "R2", "R3", "R4", "R5"]

TARIFF: Dict[str, Dict[str, float]] = {
    #         CN     VN     MX     US
    "R0": {"CN": 0.00, "VN": 0.00, "MX": 0.00, "US": 0.0},
    "R1": {"CN": 0.10, "VN": 0.05, "MX": 0.00, "US": 0.0},
    "R2": {"CN": 0.25, "VN": 0.20, "MX": 0.00, "US": 0.0},
    "R3": {"CN": 0.45, "VN": 0.40, "MX": 0.05, "US": 0.0},
    "R4": {"CN": 0.15, "VN": 0.10, "MX": 0.00, "US": 0.0},
    "R5": {"CN": 0.70, "VN": 0.60, "MX": 0.10, "US": 0.0},
}

# ----------------------------------------------------------------------------
# Ground metric between regimes for the Wasserstein ambiguity set on the
# scenario simplex: Euclidean distance between their tariff vectors over lanes.
# ----------------------------------------------------------------------------
def regime_vector(r: str) -> List[float]:
    return [TARIFF[r][o] for o in ORIGINS]


def regime_distance_matrix() -> "list[list[float]]":
    import math
    n = len(REGIMES)
    D = [[0.0] * n for _ in range(n)]
    for a in range(n):
        for b in range(n):
            va, vb = regime_vector(REGIMES[a]), regime_vector(REGIMES[b])
            D[a][b] = math.sqrt(sum((x - y) ** 2 for x, y in zip(va, vb)))
    return D


@dataclass
class Instance:
    """Bundles all parameters; lets experiments perturb a copy cleanly."""
    origins: List[str] = field(default_factory=lambda: list(ORIGINS))
    products: List[str] = field(default_factory=lambda: list(PRODUCTS))
    regimes: List[str] = field(default_factory=lambda: list(REGIMES))
    demand: Dict[str, float] = field(default_factory=lambda: dict(DEMAND))
    base_cost: Dict = field(default_factory=lambda: dict(BASE_COST))
    transport: Dict = field(default_factory=lambda: dict(TRANSPORT))
    fixed_active: Dict = field(default_factory=lambda: dict(FIXED_ACTIVE))
    open_cost: Dict = field(default_factory=lambda: dict(OPEN_COST))
    close_cost: Dict = field(default_factory=lambda: dict(CLOSE_COST))
    capacity: Dict = field(default_factory=lambda: dict(CAPACITY))
    shortfall_penalty: float = SHORTFALL_PENALTY
    tariff: Dict = field(default_factory=lambda: dict(TARIFF))

    def landed_cost(self, origin: str, product: str, regime: str) -> float:
        base = self.base_cost[(origin, product)]
        tau = self.tariff[regime][origin]
        return base * (1.0 + tau) + self.transport[origin]


if __name__ == "__main__":
    inst = Instance()
    print("Regimes:", inst.regimes)
    print("Distance matrix between regimes (tariff-vector Euclidean):")
    for row in regime_distance_matrix():
        print("  " + "  ".join(f"{v:5.2f}" for v in row))
    print("\nLanded cost of IC under each regime:")
    for r in inst.regimes:
        print(f"  {r}: " + "  ".join(f"{o}={inst.landed_cost(o,'IC',r):6.2f}" for o in inst.origins))
