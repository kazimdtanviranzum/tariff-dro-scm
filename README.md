# AI-Augmented Distributionally Robust Optimization for Supply Chain Reconfiguration under Tariff Uncertainty

Reproducible code for the paper 

The framework couples two modules in a rolling-horizon loop:

1. **Module 1 — belief updating (`src/nlp\_belief.py`).** Structured signals derived
from tariff-policy / news text are mapped by a probabilistic classifier to a
reference distribution over discrete tariff *regimes* (the **center** of an
ambiguity set). The predictive **confidence** (one minus the normalized entropy)
of that distribution is translated through an auditable affine rule into the
**Wasserstein radius** — the *radius-modulation* mechanism that is the
methodological core of the paper.
2. **Module 2 — DRO reconfiguration (`src/dro\_model.py`).** The ambiguity set
parameterizes a distributionally robust supply-chain reconfiguration model
(which sourcing lanes to keep / open / close, with capacity, switching costs and
receding-horizon amortization). The worst-case expectation over a Wasserstein
ball on the discrete scenario simplex **dualizes into a single MILP** solved with
`scipy.optimize.milp` (HiGHS) — no commercial solver required.

> \*\*Data provenance / research integrity.\*\* All numerical parameters and the
> text-derived signals in this repository are \*\*synthetic and calibrated\*\* so that
> the relative ordering of costs and tariff magnitudes is consistent with publicly
> reported facts about U.S. electronics tariffs since 2018. They are \*\*not\*\* the
> proprietary data of any firm and must not be presented as such. The synthetic
> testbed is a controlled, fully reproducible stand-in for evaluating the
> methodology with known ground truth. To apply the framework to real data, replace
> the dictionaries in `src/config.py`, the signal generator in
> `src/data\_generation.py`, and wire a real LLM through the documented interface in
> `src/nlp\_belief.py` (`PLUG\_IN\_LLM`).

## Installation

```bash
pip install -r requirements.txt
```

Requires Python ≥ 3.10. Core dependencies: NumPy, SciPy (≥ 1.11, for
`scipy.optimize.milp`), scikit-learn, pandas, matplotlib, Pillow.

## Reproduce everything

```bash
python run\_all.py
```

This runs the belief-model evaluation, the rolling-horizon backtest (single seed
and a 7-seed stability check), the value-of-information / price-of-robustness /
materiality experiments, and regenerates every figure into `results/`.

## Repository layout

```
tariff-dro-scm/
├── run\_all.py              # one-command reproduction of all results + figures
├── requirements.txt
├── LICENSE                 # MIT
├── src/
│   ├── config.py           # sets, costs, capacities, tariff regimes, ground metric
│   ├── data\_generation.py  # synthetic 2018–2026 regime path + leading signals
│   ├── nlp\_belief.py        # Module 1: signal → (reference distribution, radius)
│   ├── dro\_model.py         # Module 2: Wasserstein-DRO reconfiguration MILP
│   ├── backtest.py         # rolling-horizon out-of-sample policy comparison
│   ├── experiments.py      # EVPI / VSS, ε-sweep, materiality (responsiveness↔stability)
│   ├── extended\_experiments.py  # ablation, signal-quality, tail-risk, radius/lead-time sensitivity
│   ├── figures.py          # main manuscript figures (Figs 1–6)
│   └── make\_assets.py      # framework schematic + equation images
└── results/                # generated JSON summary, figures, equation PNGs
```

## Run individual components

```bash
cd src
python config.py           # print regimes, ground-metric distances, landed costs
python data\_generation.py  # summarize the synthetic test-bed
python nlp\_belief.py       # belief-model out-of-sample accuracy / log-loss
python dro\_model.py        # effect of the Wasserstein radius on the DRO solution
python backtest.py         # the headline policy-comparison table
python experiments.py      # EVPI/VSS, ε-sweep, materiality sweep
python figures.py          # write main figures (Figs 1–6) to ../results/
python extended\_experiments.py  # ablation, signal-quality, tail-risk, radius/lead-time (Figs 7–9, Tables 3–5)
```

## Extended analyses (Tables 3–5, Figures 7–9)

`src/extended\_experiments.py` reproduces the additional studies that localize where
the framework's value originates:

* **Component ablation (Table 3).** Disabling one mechanism at a time shows horizon
amortization is decisive (without it cost rises \~8% and the model never
repositions), robustness contributes \~1.6 points and halves churn, and the leading
signal accounts for the gap to the static policy.
* **Robustness to signal quality (Figure 7).** As the share of misleading-signal
months grows, the non-robust stochastic policy degrades and eventually does worse
than ignoring signals entirely, while the adaptive policy stays robust because
conflicting evidence widens its ambiguity set.
* **Tail-risk and stress-window analysis (Table 4).** The adaptive policy has the
lowest monthly-cost CVaR among causal policies and matches the clairvoyant optimum
during the severe-regime window.
* **Radius-bound sensitivity (Figure 8).** Realized cost varies by only \~0.4% across
a grid of (ε\_min, ε\_max), so the result is not an artifact of one radius setting.
* **Belief calibration (Figure 9).** The unseen severe regime is predicted as its
economically adjacent escalation regime (a decision-harmless near-miss), and the
classifier is mildly overconfident — itself a motivation for the robustness layer.
* **Value of lead time (Table 5).** Performance degrades gracefully as the signal must
forecast further ahead.

## The model (Module 2)

With active-lane binaries `y`, open/close moves `(o, c)` relative to incumbent
`y⁰`, recourse flows `x` and shortfall `u`, reference distribution `p̂`, ground
metric `d`, and radius `ε`, the decision problem

```
min  F(y) + K(o,c) + max\_{p : W₁(p, p̂) ≤ ε}  Σ\_s p\_s C\_s(x)
```

dualizes (free multipliers αₛ, λ ≥ 0) to the MILP

```
min  F(y) + K(o,c) + Σ\_s' p̂\_s' α\_s' + ε·λ
s.t. C\_s(x) − α\_s' − λ·d(s,s') ≤ 0     ∀ s, s'
     demand, linking (x ≤ D·y), capacity, switching;  y ∈ {0,1}, λ ≥ 0, α free.
```

Setting `ε = 0` recovers the sample-average stochastic program; increasing `ε`
monotonically raises the worst-case objective and drives the configuration toward
lanes that stay economical across more regimes. `dro\_model.py` includes a sanity
check that `ε = 0` reproduces the stochastic solution exactly.

## Headline result (out-of-sample backtest, seed 7, 42 months)

|Policy|Total cost|Switching|Reconfigs|Gap to clairvoyant LB|
|-|-:|-:|-:|-:|
|ORACLE (clairvoyant lower bound)|5,309,570|50,000|3|—|
|**ADAPTIVE (proposed)**|**5,316,370**|50,000|3|**+0.13%**|
|REACTIVE|5,356,490|72,500|3|+0.88%|
|STOCHASTIC|5,402,580|95,500|8|+1.75%|
|DETERMINISTIC|5,422,900|118,500|8|+2.13%|
|STATIC-DRO|5,454,030|13,000|1|+2.72%|

The adaptive policy is the best causal policy across all seven seeds tested, mainly
by avoiding the reconfiguration churn of point-forecast policies and by repositioning
ahead of a severe, previously unseen tariff regime that static-DRO never adapts to.

## Wiring in a real LLM

`src/nlp\_belief.py` documents the single interface to replace
(`extract\_signal(documents) -> np.ndarray`). Implement it with an LLM call using a
JSON-schema-constrained prompt that returns, per document, action type, affected
(HS-mapped) lanes, magnitude, timeline, implementation stage, and source
reliability; aggregate across documents into the signal vector. No other change is
required.

## Citation

If you use this code, please cite the accompanying paper (details to be completed
on acceptance).

## License

MIT — see `LICENSE`.

