# DK1 vs DK2 — Regime-Switching HMM for Danish Electricity Spot Prices

Comparative analysis of the two Danish electricity bidding zones — **DK1**
(Western Denmark, AC-connected to Germany, wind-dominated) and **DK2**
(Eastern Denmark, AC-connected to Sweden / Norway, more hydro influence) —
using the two-regime hidden Markov model of
[Janczura & Weron (2010)](https://www.sciencedirect.com/science/article/abs/pii/S0140988310000885).

The same model is fit independently to both zones on daily Elspot prices
1999-07-01 → 2020-12-31 (cut before the 2021 energy crisis) and the resulting
regime dynamics, parameter estimates, simulation realism and cross-zone spike
synchronisation are compared side by side.

This repository contains the code, data and figures behind a short paper-style
write-up produced for the AMAS course at the Niels Bohr Institute.

---

## Highlights

### Regime classification on deseasonalised prices
Two-panel reconstruction of the latent regime sequence: the base regime
follows mean-reverting noise; red dots mark days the model assigns to the
spike regime. The Nov 28, 2005 outlier is highlighted because it appears as
a clean spike in DK2 but only a mild excursion in DK1 — a single-day
illustration that the same physical event can sit in different regimes
depending on which zone you look at.

![Regimes — deseasonalised](figures/fig_comp_regimes_deseas.png)

### Deseasonalisation: DoW median + STL vs. wavelet S8
Weekly and monthly profiles before/after each deseasonalisation method.
Day-of-week median + STL (period 365, robust) collapses the weekly cycle
from a 9.2 EUR/MWh spread to 1.5, while keeping the monthly structure
realistic. This is the input to the HMM.

![Deseasonalisation diagnostics — DK1](figures/fig_deseason_dk1.png)

### EM convergence
Log-likelihood per EM iteration for both zones. Both fits converge cleanly
and monotonically — DK2 reaches its plateau slightly faster than DK1.

![EM convergence](figures/fig_comp_convergence.png)

### Cross-zone spike synchronisation
Conditional spike-occurrence rates. A DK1 spike day is **24.2%** likely to
be a DK2 spike day, vs. a baseline DK2 spike rate of 3.6%. The reverse is
even stronger: a DK2 spike day is **57.7%** likely to also be a DK1 spike
day vs. a 1.5% baseline. Spikes are therefore not independent shocks per
zone — they are heavily synchronised, which the marginal HMMs do not
capture.

![Cross-zone spike co-occurrence](figures/fig_comp_cond_spike.png)

---

## The model

For each zone, the deseasonalised price $X_t$ follows a two-state regime
switching process with latent state $R_t \in \{\text{base},\,\text{spike}\}$
governed by a 2×2 transition matrix $P$:

**Base regime** — mean-reverting Euler discretisation with heteroskedastic
volatility:

$$X_{t+1} - X_t = \alpha_1 - \beta\,X_t + \sigma_1\,X_t^{\gamma}\,\varepsilon_t,
\qquad \varepsilon_t \sim \mathcal{N}(0,1).$$

**Spike regime** — shifted log-normal above a threshold $m$:

$$\log(X_t - m) \sim \mathcal{N}(\alpha_2,\,\sigma_2^2).$$

Parameters $(\alpha_1,\beta,\sigma_1,\gamma,\alpha_2,\sigma_2,m,P)$ are
fit by Expectation-Maximisation. The E-step uses standard
forward-backward to obtain the posterior regime probabilities
$\gamma_t(i) = \mathbb{P}(R_t = i \mid X_{1:T})$; the M-step solves the
weighted MLE of each regime's emission and re-estimates $P$.

---

## Data

`Elspotprices_DK1.csv` and `Elspotprices_DK2.csv` are hourly day-ahead
spot prices (EUR/MWh) downloaded from
[Energi Data Service](https://www.energidataservice.dk/) (Energinet, public
domain). They are aggregated to daily means and trimmed to
1999-07-01 → 2020-12-31. DK2 starts at the dashed line in the regime plot
above — the early DK1-only stretch is masked out of the joint comparison.

Pre-2021 cut is deliberate: the 2021–2023 European gas-price crisis
breaks the stationarity assumption of the base regime, and including
those years contaminates the fit.

---

## Repository contents

```
.
├── DK1_vs_DK2_comparison.ipynb   # ★ main analysis notebook
├── fit_hmm_comparison.py         #   standalone EM fitter — produces .pkl
├── deseason_diagnostic.ipynb     #   deseasonalisation method comparison
├── sanity_check.ipynb            #   KS validation: fit HMM to its own simulations
├── Elspotprices_DK1.csv          #   raw hourly DK1 spot prices
├── Elspotprices_DK2.csv          #   raw hourly DK2 spot prices
├── hmm_comparison_results.pkl    #   cached EM fit (so the notebook is fast)
└── figures/                      #   PDF (paper) + PNG (README) of every figure
```

Auxiliary notebooks:
- `deseason_diagnostic.ipynb` — compares raw / DoW+STL / DoW+Wavelet S8
  deseasonalisations on DK1 with weekly, monthly, ACF and histogram views.
- `sanity_check.ipynb` — fits the HMM to data simulated from itself and
  confirms regime-conditional KS p-values come out uniform (a precondition
  for trusting the same test on real data).

---

## Reproducing

```bash
python -m venv .venv && source .venv/bin/activate        # or PowerShell equiv.
pip install numpy pandas scipy matplotlib statsmodels jupyter

# 1) (optional) re-fit the HMM from scratch — overwrites hmm_comparison_results.pkl
python fit_hmm_comparison.py

# 2) Run the analysis notebook — loads the cached fit and produces every figure
jupyter notebook DK1_vs_DK2_comparison.ipynb
```

Re-fitting takes a few minutes on a laptop; the notebook itself runs in
seconds once `hmm_comparison_results.pkl` is present.

The notebook uses LaTeX for axis labels (`text.usetex=True`) so a working
TeX install is needed if you want exact replicas of the figures. Disable
the LaTeX block at the top of cell 1 if you don't want to install TeX —
the analysis is unaffected.

---

## Reference

Janczura, J., & Weron, R. (2010).
*An empirical comparison of alternate regime-switching models for
electricity spot prices.*
**Energy Economics**, 32(5), 1059–1073.

---

Holger Christiansen — AMAS, Niels Bohr Institute, University of Copenhagen.
