# LLM-RARR: Large Language Model-Assisted Response-Adaptive Rerandomization

Official code repository for:

> **Large language model-assisted response-adaptive rerandomization for two-arm clinical trials**  
> Yuanke Qu and Hengtao Zhang*  
> School of Computer Science and Engineering, Guangdong Ocean University, Yangjiang, Guangdong 529500, China

---

## 1. Overview

`LLM-RARR` is a sequential batch randomization design for two-arm clinical trials with continuous outcomes (higher values preferred) that integrates locked pretreatment language-model forecasts alongside structured baseline covariates without distorting exact marginal assignment probabilities.

At each adaptive batch, the design separates target probability formation from joint covariate screening:
1. **Online Bayesian calibration:** A conjugate Gaussian ridge working regression updates solely from accrued trial outcomes and maps each participant's posterior superiority probability $\pi_i$ into a bounded target probability $q_i = (1 + \pi_i)/3 \in [1/3, 2/3]$ (capping individual inverse probability weights at $3$).
2. **Sign-symmetric batch rerandomization:** The randomization service draws a single fair-coin active subset $S$ with inclusion probabilities $r_i = 2\min(q_i, 1 - q_i)$, fixes favored-arm assignments outside $S$, and redraws independent fair signs $\bm{e} \in \{-1, 1\}^S$ until the posterior-uncertainty quadratic form satisfies $\bm{e}^\top H_{SS} \bm{e} \le \mathrm{tr}(H_{SS})$.
3. **Exact-marginal AIPW inference:** Sign symmetry preserves every participant's exact marginal assignment probability $q_i$ (Proposition 1), the trace threshold guarantees nonincreasing single-batch conditional working-model posterior risk relative to unscreened independent draws at the same history (Proposition 2), and a Rademacher chaos bound keeps expected proposals bounded above by $15 + 10\sqrt{3} \approx 32.32$ independently of batch size (Proposition 3).

This repository distributes **clean executable code and minimal offline inputs only** (no precomputed results or manuscript files are tracked; running the scripts generates `results/` and figures locally). The entire codebase is consolidated into **three self-contained, well-commented Python scripts** and runs **fully offline** without external API keys.

### Repository Structure

```text
.
├── llm_rarr.py              # Core reusable LLMRARRDesign API, CR/RARR comparators & --verify self-check
├── run_studies.py           # Unified offline runner: primary ADEMP sims, ablations/stress, SMMR checks, trajectories & apps
├── build_paper_assets.py    # Generates all LaTeX tables, numeric macros & 6 publication figures locally from results/
├── config.json              # Primary simulation parameters (N=200, K=20, n=10, R=3000)
├── requirements.txt         # Minimal Python dependencies (numpy, pandas, scipy, matplotlib)
├── inputs/                  # Minimal offline inputs (synthetic profiles, locked live LLM scores, ACTG 175 data)
└── LICENSE                  # MIT License
```

---

## 2. Quick Start: Calling `LLMRARRDesign` in a New Adaptive Trial

You can drop `LLMRARRDesign` directly into any new two-arm sequential batch clinical trial with continuous outcomes. In prospective deployment, lock the LLM prompt, model snapshot, and forecast standardization constants on an external screening or historical reference sample before batch 1, then call `.fit()`, `.assign_batch()`, `.aipw_scores()`, and `.estimate()` sequentially.

```python
import numpy as np
from llm_rarr import LLMRARRDesign, standardize_forecasts

rng = np.random.default_rng(2026)

# 1. Lock standardization constants on an external pre-trial reference sample
ref_f0 = rng.normal(4.5, 1.2, size=200)  # raw LLM arm-0 forecasts
ref_f1 = rng.normal(5.4, 1.4, size=200)  # raw LLM arm-1 forecasts
_, locked_stats = standardize_forecasts(ref_f0, ref_f1)

# 2. Initialize the LLM-RARR design (unit standardized slope prior scale = 1.0)
design = LLMRARRDesign(prior_scale=1.0)

n_batches, batch_size = 20, 10
Z_hist, W_hist, Y_hist, batch_scores = [], [], [], []

# 3. Sequential batch enrollment, randomization, and outcome accrual
for k in range(n_batches):
    # Incoming batch baseline covariate + locked LLM forecasts
    s_cur = rng.choice([-1.0, 1.0], size=batch_size)
    raw_f0 = rng.normal(4.5, 1.2, size=batch_size)
    raw_f1 = raw_f0 + 0.8 + 0.9 * s_cur + rng.normal(0.0, 0.5, size=batch_size)
    (g0, g1), _ = standardize_forecasts(raw_f0, raw_f1, *locked_stats)

    # Leading intercept column + standardized covariates and locked forecasts
    Z_cur = np.column_stack([np.ones(batch_size), s_cur, g0, g1])

    # Fit online conjugate posterior from accrued history (None until n0,n1>=1, m>4, Q>0)
    state = (
        design.fit(np.vstack(Z_hist), np.concatenate(W_hist), np.concatenate(Y_hist))
        if Z_hist
        else None
    )

    # Generate batch assignments W and exact marginal probabilities q in [1/3, 2/3]
    batch = design.assign_batch(Z_cur, rng=rng, state=state)

    # Observe continuous outcomes Y (replace this simulator line with real trial outcomes)
    Y_cur = (
        4.5 + 0.5 * s_cur + batch.W * (0.8 + 0.9 * s_cur)
        + rng.normal(0.0, 2.5, size=batch_size)
    )

    # Compute exact-marginal AIPW scores using pre-randomization predictions and q
    psi = design.aipw_scores(batch.W, Y_cur, batch.q, batch.predictions)
    batch_scores.append(psi)

    Z_hist.append(Z_cur)
    W_hist.append(batch.W)
    Y_hist.append(Y_cur)

# 4. Primary batch-level AIPW inference + weight-free terminal standardized check
res = design.estimate(batch_scores, alpha=0.05)
tau_std = design.standardized_estimate(
    np.vstack(Z_hist), np.concatenate(W_hist), np.concatenate(Y_hist)
)
print(
    f"AIPW ATE = {res.tau:.3f} (SE = {res.se:.3f}, "
    f"95% CI = [{res.ci[0]:.3f}, {res.ci[1]:.3f}], p = {res.p_value:.4f})"
)
print(f"Terminal ridge-standardized ATE = {tau_std:.3f}")
```

### Key Reusable Functions in `llm_rarr.py`

- **`LLMRARRDesign(prior_scale=1.0)`**: Reusable learner/design interface exposing `.fit()`, `.predict()`, `.target_probabilities()`, `.assign_batch()`, `.aipw_scores()`, `.estimate()`, and `.standardized_estimate()`.
- **`standardize_forecasts(f0, f1, mean0, sd0, mean1, sd1)`**: Computes or applies locked pre-enrollment standardization constants.
- **`calibration`, `target_probabilities`, `sign_symmetric_reject`, `balanced_randomization`**: Low-level functional primitives matching Section 2 of the manuscript.
- **`complete_randomization`, `rarr_candidate_probabilities`, `rarr_select_batch`**: Reference comparators for batch-wise 1:1 complete randomization (CR) and finite-pool response-adaptive rerandomization (RARR) with exact $2^n$ post-selection marginal probability enumeration.

---

## 3. Reproducing All Simulations, Applications, Tables, and Figures Locally

### Environment Setup

Python 3.10–3.12 is recommended.

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### Step 1: Mathematical & API Verification (< 5 seconds)

Verifies the 101-point response-adaptive target optimum, exact 6-patient enumeration of Propositions 1–3 (max marginal error $1.11 \times 10^{-16}$, conditional posterior risk reduction $195.3460 \to 150.3441$ [$23.04\%$], exact expected proposals $1.7438$), empirical marginal accuracy over 20,000 draws, and the `LLMRARRDesign` sequential API:

```bash
python llm_rarr.py --verify
```

### Step 2: Fast Smoke Test (< 10 seconds)

Runs 5 paired trials per primary regime (`aligned`, `weak`, `shifted`, `H0`) for CR, RARR, and LLM-RARR, writing outputs locally to `results/quick/`:

```bash
python run_studies.py --quick --workers 1
```

### Step 3: Full End-to-End Reproduction of Simulations, Applications & Figures ($R = 3{,}000$)

All studies run **100% offline** using the locked pre-enrollment inputs in `inputs/` and save local CSV summaries under `results/` and publication figures/tables under `paper/generated/`:

```bash
# 1. Primary 4-regime ADEMP benchmark (Tables 1–2, Figure 2)
python run_studies.py --primary --reps 3000 --workers 4

# 2. Sequential batch trajectories k = 1..20 (Figure 3)
python run_studies.py --study trajectories --reps 3000 --workers 4

# 3. Mechanism ablations, RARR tail forensics, neutral 1-patient live-LLM & stress checks (Table 3, Figure 4, Web Table S2, Web Figure S2)
python run_studies.py --diagnostics --reps 3000 --workers 4

# 4. Clinical-guidance live-LLM sensitivity & ACTG 175 plasmode (Table 4, Figure 5)
python run_studies.py --application --reps 3000 --workers 4

# 5. Independent 12,000-trial null verification, RARR parameter sensitivity & full 3,000-trial batch discrepancy (Web Tables S3–S4, Web Figure S1)
python run_studies.py --study smmr --reps 3000 --null12k-reps 12000 --workers 4

# 6. Generate all LaTeX tables, numeric macros & all 6 publication figures locally
python build_paper_assets.py

# Or run the entire pipeline (verify + all studies + all tables & figures) in one command:
python run_studies.py --study all --reps 3000 --null12k-reps 12000 --workers 4
```

---

## 4. Contact, Citation, and License

### Contact

- **Corresponding Author:** Hengtao Zhang (`zhanght@gdou.edu.cn`)
- **First Author:** Yuanke Qu
- **Affiliation:** School of Computer Science and Engineering, Guangdong Ocean University, Yangjiang, Guangdong 529500, China

For questions, bug reports, or collaboration inquiries, please open a GitHub issue or email `zhanght@gdou.edu.cn`.

### Citation

If you use this code or design in your research, please cite:

```bibtex
@article{qu2026llmrarr,
  title   = {Large language model-assisted response-adaptive rerandomization for two-arm clinical trials},
  author  = {Qu, Yuanke and Zhang, Hengtao},
  journal = {arXiv preprint},
  year    = {2026}
}
```

### Data Attribution & License

The de-identified ACTG 175 dataset (`inputs/actg175.csv`) originates from AIDS Clinical Trials Group Study 175 (Hammer et al., 1996, *New England Journal of Medicine*) and is publicly available through the UCI Machine Learning Repository. All code in this repository is released under the [MIT License](LICENSE).
