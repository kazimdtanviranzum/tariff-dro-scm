"""
data_generation.py
==================
Generates the SYNTHETIC test-bed used by the backtest:

  (a) a monthly *true* tariff-regime path from 2018-01 to 2026-06, whose
      episodes are calibrated to publicly known U.S.-China tariff history
      (Section 301 onset, escalation, "phase one" partial de-escalation,
      an elevated plateau, and a renewed 2025-26 broad escalation); and

  (b) for each month, a vector of "policy/news signal" features that *lead*
      the regime change by a short horizon (the informational lead time the
      framework exploits).  In a deployed system these features would be the
      structured output of an LLM reading official notices and news (see
      nlp_belief.py).  Here they are simulated as draws conditioned on the
      upcoming regime plus noise and occasional misleading signals, so that
      the belief model has a genuine, non-trivial learning problem.

Everything is reproducible from a fixed seed.  NOTHING here is real firm or
real news data; it is a controlled stand-in for methodology demonstration.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List
import numpy as np
import pandas as pd

from config import REGIMES, TARIFF, ORIGINS

REGIME_INDEX = {r: i for i, r in enumerate(REGIMES)}

# Stylised episode timeline (recognisable but simplified).
#
# The first 60 months (2018-01 .. 2022-12) form the *training* block on which
# the belief model is fitted; the final 42 months (2023-01 .. 2026-06) form the
# out-of-sample *backtest* block.  The timeline is deliberately OSCILLATING so
# that the backtest contains repeated reconfiguration decisions in which timing
# matters: tariffs escalate (favouring nearshoring), ease (favouring the Asian
# bloc), and escalate again.  The severe regime R5 never appears in the training
# block, so the belief model must extrapolate to a genuinely novel stress state
# -- the setting in which a robust (large-radius) ambiguity set should pay off.
EPISODES = [
    # ---- training block (60 months) ----
    ("2018-01", "2018-05", "R0"),   # pre-tariff baseline
    ("2018-06", "2018-08", "R1"),   # first Section-301 tranches (~10%)
    ("2018-09", "2019-04", "R2"),   # escalation to ~25% on China
    ("2019-05", "2019-12", "R3"),   # broad Asia escalation / threats widen
    ("2020-01", "2020-12", "R4"),   # "phase one" partial de-escalation
    ("2021-01", "2022-12", "R2"),   # elevated China plateau
    # ---- out-of-sample backtest block (42 months) ----
    ("2023-01", "2023-08", "R3"),   # renewed broad escalation
    ("2023-09", "2024-06", "R4"),   # partial easing
    ("2024-07", "2025-02", "R2"),   # plateau
    ("2025-03", "2025-08", "R3"),   # escalation again
    ("2025-09", "2026-06", "R5"),   # severe broad escalation (novel stress)
]

# Signal "fingerprints": expected feature means conditioned on the regime that
# is about to take effect.  Features (5):
#   f0 escalation_language   f1 deescalation_language
#   f2 new_tariff_magnitude  f3 breadth (countries drawn in)
#   f4 source_reliability_weighted_intensity
SIGNAL_MEAN = {
    "R0": np.array([0.10, 0.55, 0.05, 0.05, 0.20]),
    "R1": np.array([0.55, 0.20, 0.30, 0.10, 0.45]),
    "R2": np.array([0.65, 0.15, 0.55, 0.15, 0.60]),
    "R3": np.array([0.80, 0.10, 0.60, 0.65, 0.75]),
    "R4": np.array([0.20, 0.70, 0.15, 0.10, 0.40]),
    "R5": np.array([0.95, 0.05, 0.90, 0.85, 0.90]),
}
SIGNAL_SD = 0.18           # feature noise
MISLEAD_PROB = 0.12        # fraction of months with a misleading signal
LEAD_MONTHS = 1            # signals anticipate the regime LEAD_MONTHS ahead


@dataclass
class TestBed:
    dates: List[str]
    regime: List[str]          # true regime in effect each month
    regime_idx: np.ndarray
    signals: np.ndarray        # (T, 5) leading signal features
    next_regime_idx: np.ndarray  # label the signal is informative about


def _month_range(start: str, end: str) -> List[str]:
    return [d.strftime("%Y-%m")
            for d in pd.date_range(start=start + "-01", end=end + "-01", freq="MS")]


def build_testbed(seed: int = 7, signal_sd: float = None,
                  mislead_prob: float = None, lead_months: int = None) -> TestBed:
    rng = np.random.default_rng(seed)
    sd = SIGNAL_SD if signal_sd is None else signal_sd
    mp = MISLEAD_PROB if mislead_prob is None else mislead_prob
    lead = LEAD_MONTHS if lead_months is None else lead_months

    # expand episodes into a monthly regime path
    dates, regime = [], []
    for start, end, r in EPISODES:
        for m in _month_range(start, end):
            dates.append(m); regime.append(r)
    T = len(dates)
    regime_idx = np.array([REGIME_INDEX[r] for r in regime])

    # the regime each month's signal "points at" = regime `lead` months ahead
    next_idx = np.empty(T, dtype=int)
    for t in range(T):
        next_idx[t] = regime_idx[min(t + lead, T - 1)]

    # generate signal features conditioned on next_idx (with noise + misleads)
    signals = np.zeros((T, 5))
    for t in range(T):
        target = REGIMES[next_idx[t]]
        mu = SIGNAL_MEAN[target].copy()
        if rng.random() < mp:                          # misleading month
            wrong = REGIMES[rng.integers(len(REGIMES))]
            mu = 0.5 * mu + 0.5 * SIGNAL_MEAN[wrong]
        signals[t] = np.clip(mu + rng.normal(0, sd, size=5), 0.0, 1.0)

    return TestBed(dates, regime, regime_idx, signals, next_idx)


if __name__ == "__main__":
    tb = build_testbed()
    print(f"Test-bed: {len(tb.dates)} months, {tb.dates[0]} .. {tb.dates[-1]}")
    import collections
    print("Regime month-counts:", dict(collections.Counter(tb.regime)))
    print("\nSample (date, true regime, signal[escalation,deescal,mag,breadth,intensity]):")
    for t in [0, 8, 20, 50, 90, len(tb.dates) - 1]:
        s = "  ".join(f"{v:.2f}" for v in tb.signals[t])
        print(f"  {tb.dates[t]}  {tb.regime[t]:3s}  [{s}]")
