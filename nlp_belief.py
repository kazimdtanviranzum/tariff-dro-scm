"""
nlp_belief.py
=============
Module 1 of the framework: the belief-updating bridge between unstructured
tariff-policy text and the optimization model's ambiguity set.

In a *deployed* system this module would (i) read official trade notices and
curated news with an LLM, (ii) extract structured, auditable fields per
country-product lane (action type, magnitude, timeline, source-reliability-
weighted confidence), and (iii) aggregate them into the numeric signal vector
consumed below.  Steps (i)-(ii) require a live LLM + corpus and are intentionally
factored out behind a clean interface (`signal -> belief`).  See `PLUG_IN_LLM`
below for exactly where to wire a real model (e.g., an Anthropic or open-weights
LLM with a JSON-schema-constrained extraction prompt).

What this file *does* implement and run for real:
  * a trained probabilistic classifier  f: signal_features -> P(next regime),
    giving the **reference distribution** (center) of the ambiguity set; and
  * a deterministic, auditable map from the predictive **confidence** of that
    distribution to the **Wasserstein radius** eps_t -- the radius-modulation
    mechanism that is the methodological core of the framework:
        confident, agreeing signals  -> small eps  (trust the center)
        conflicting / vague  signals -> large eps  (hedge more robustly).

The classifier is a genuine scikit-learn model with reported out-of-sample
log-loss / accuracy; only its *input* (the LLM-extracted signal) is simulated.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, accuracy_score

from config import REGIMES

PLUG_IN_LLM = """
To use real text instead of simulated signals, implement:

    def extract_signal(documents: list[str]) -> np.ndarray:
        # Call an LLM with a JSON-schema-constrained prompt that returns,
        # per document: action_type, affected_lanes (HS-mapped), magnitude,
        # timeline, implementation_stage, source_reliability. Aggregate across
        # documents (Bayesian source-reliability discounting) into the 5-D
        # vector [escalation, deescalation, magnitude, breadth, intensity].
        ...

and feed its output to BeliefModel.predict_belief(). No other change is needed.
"""


def _entropy(p: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1.0)
    return float(-(p * np.log(p)).sum())


@dataclass
class Belief:
    phat: np.ndarray     # reference distribution over REGIMES (sums to 1)
    eps: float           # Wasserstein radius for the ambiguity set
    confidence: float    # 1 - normalized entropy in [0,1]


class BeliefModel:
    """Trained signal -> belief mapping with confidence-modulated radius."""

    def __init__(self, eps_min: float = 0.01, eps_max: float = 0.18,
                 smoothing: float = 0.04):
        self.clf = LogisticRegression(max_iter=2000, C=2.0)
        self.eps_min = eps_min      # radius under maximal confidence
        self.eps_max = eps_max      # radius under maximal ambiguity
        self.smoothing = smoothing  # uniform mass kept on every regime
        self.classes_ = None
        self._fitted = False

    # -- training on the historical (pre-sample) block ---------------------
    def fit(self, signals: np.ndarray, next_regime_idx: np.ndarray) -> "BeliefModel":
        self.clf.fit(signals, next_regime_idx)
        self.classes_ = self.clf.classes_
        self._fitted = True
        return self

    def _aligned_proba(self, signal_row: np.ndarray) -> np.ndarray:
        """Return P over the full REGIMES ordering (classes the model never
        saw in training get probability 0)."""
        proba = self.clf.predict_proba(signal_row.reshape(1, -1))[0]
        full = np.zeros(len(REGIMES))
        for c, pr in zip(self.classes_, proba):
            full[c] = pr
        s = full.sum()
        full = full / s if s > 0 else np.ones(len(REGIMES)) / len(REGIMES)
        # keep full support: mix with uniform (handles regimes unseen in training)
        K = len(REGIMES)
        full = (1.0 - self.smoothing) * full + self.smoothing * (np.ones(K) / K)
        return full / full.sum()

    # -- belief for a single month ----------------------------------------
    def predict_belief(self, signal_row: np.ndarray) -> Belief:
        assert self._fitted, "call fit() first"
        phat = self._aligned_proba(signal_row)
        H = _entropy(phat)
        Hmax = np.log(len(REGIMES))
        norm_H = H / Hmax                      # 0 (certain) .. 1 (uniform)
        confidence = 1.0 - norm_H
        eps = self.eps_min + (self.eps_max - self.eps_min) * norm_H
        return Belief(phat=phat, eps=eps, confidence=confidence)

    # -- out-of-sample evaluation -----------------------------------------
    def evaluate(self, signals: np.ndarray, y_idx: np.ndarray) -> dict:
        proba = np.vstack([self._aligned_proba(s) for s in signals])
        pred = proba.argmax(axis=1)
        labels = list(range(len(REGIMES)))
        return {
            "accuracy": accuracy_score(y_idx, pred),
            "log_loss": log_loss(y_idx, proba, labels=labels),
            "n": len(y_idx),
        }


if __name__ == "__main__":
    from data_generation import build_testbed
    tb = build_testbed()
    split = 60                                  # train on first 60 months
    bm = BeliefModel().fit(tb.signals[:split], tb.next_regime_idx[:split])
    metrics = bm.evaluate(tb.signals[split:], tb.next_regime_idx[split:])
    print("Belief-model out-of-sample performance:")
    print(f"  months tested : {metrics['n']}")
    print(f"  accuracy      : {metrics['accuracy']:.3f}")
    print(f"  log-loss      : {metrics['log_loss']:.3f}")
    print("\nExample beliefs (date -> reference dist, eps, confidence):")
    for t in [split, split + 5, split + 20, len(tb.dates) - 1]:
        b = bm.predict_belief(tb.signals[t])
        dist = " ".join(f"{r}:{p:.2f}" for r, p in zip(REGIMES, b.phat))
        print(f"  {tb.dates[t]}  [{dist}]  eps={b.eps:.3f}  conf={b.confidence:.2f}")
