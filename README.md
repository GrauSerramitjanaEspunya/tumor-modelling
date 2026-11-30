```markdown
# Mechanistic Modelling of Tumor Growth and Treatment Response in Xenograft Mice: A Discrete-Time Hierarchical Logistic Approach

A discrete-time mechanistic modeling study quantifying glioma xenograft growth kinetics and treatment efficacy across untreated control, drug monotherapy, radiation monotherapy, and combination therapy cohorts. 

Moving iteratively from global deterministic logistic and acquired-resistance formulations to a **discrete-time hierarchical truncated logistic model**, this repository implements bilevel parameter estimation, residual diagnostics, 5-fold cross-validation (with Bayesian fast-adaptation), cluster-level bootstrap uncertainty quantification, and local sensitivity analysis.

The full IEEE-formatted manuscript is available directly in [`report.pdf`](report.pdf).

## Repository Structure

```text
├── figures/                                   # Diagnostic, validation, and sensitivity plots
├── notebooks/                                 # End-to-end analysis and figure generation
│   ├── 01_eda.ipynb                           # Exploratory data analysis & heteroscedasticity checks
│   ├── 02_initial-model-fitting.ipynb         # Baseline & two-population model optimization
│   ├── 03_initial-model-validation.ipynb      # Failure diagnostics (autocorrelation & censoring bias)
│   ├── 04_improved-model-fitting.ipynb        # Hierarchical truncated model (Day <= 15) bilevel fit
│   ├── 05_improved-model-validation.ipynb     # Residual tests, Durbin-Watson, 5-fold CV, bootstrap & sensitivity
│   └── 06_improved_model_interpretation.ipynb # Parameter interpretation & literature benchmark
├── src/                                       # Core reusable Python modules
│   ├── data_processing/
│   │   └── preprocess.py                      # Data loading and cleaning
│   └── models/
│       ├── tumor_model_basic.py               # Baseline single-population logistic simulator
│       ├── fit_model_basic.py                 # Differential Evolution fitting for baseline model
│       ├── tumor_model_advanced.py            # Two-population acquired resistance simulator
│       ├── fit_model_advanced.py              # Differential Evolution fitting for resistance model
│       ├── improved_model.py                  # Hierarchical truncated logistic model (Day <= 15)
│       └── fit_improved_model.py              # Bilevel optimization (Differential Evolution + L-BFGS-B)
├── .gitignore
├── README.md
├── report.pdf                                 # Final IEEE-formatted report
└── requirements.txt                           # Python dependencies

```

## Dataset Description & Setup (Excluded from Repository)

The longitudinal tumor volume dataset analyzed in this study was obtained from the Teaching of Statistics in the Health Sciences (TSHS) Resources Portal, originating from a preclinical human glioblastoma xenograft experiment. It contains serial tumor volume measurements across $N = 37$ mice initialized with baseline volumes between $40$ and $60~\text{mm}^3$, randomized into four experimental cohorts: (1) Control ($n = 8$), (2) Drug monotherapy ($n = 10$), (3) Radiation monotherapy ($n = 10$), and (4) Combination therapy ($n = 9$). Tumor dimensions were recorded on weekdays over a four-week observation window.

The `data/` directory is excluded from version control. To reproduce the analysis locally:

1. Download the longitudinal glioma xenograft dataset from the [TSHS Resources Portal](https://causeweb.org/tshs/tumor-growth/).
2. Create a `data/` folder in the project root and place the raw dataset file inside it (matching the input path expected by `src/data_processing/preprocess.py`).

## Installation & Reproduction

1. Clone the repository and install dependencies:
```bash
git clone <your-repo-url>
cd <your-repo-name>
pip install -r requirements.txt

```


2. Run the preprocessing script located at `src/data_processing/preprocess.py`.
3. Execute the notebooks inside `notebooks/` in numerical order (`01` through `06`). Each notebook imports the simulators and optimizers from `src/models` and exports all figures to `figures/`.

## Summary of Key Findings

* **Architectural Pivot:** Fixing a Gaussian prior ($\sigma_r = 0.20~\text{day}^{-1}$) on mouse-specific growth random effects ($\eta_i$) and truncating calibration at Day 15 eliminates parameter boundary saturation and late-stage ethical censoring bias.
* **Therapeutic Efficacy:** Drug monotherapy ($\alpha_2 = 0.102~\text{day}^{-1}$) extends tumor doubling time by $54\%$ ($3.66$ vs. $2.37~\text{days}$ in controls), followed by combination therapy ($\alpha_4 = 0.081~\text{day}^{-1}$, $t_{\text{double}} = 3.29~\text{days}$), whereas radiation monotherapy ($\alpha_3 = 0.032~\text{day}^{-1}$, $95\%$ CI: $[0.000, 0.079]$) shows negligible single-agent efficacy.
* **Identifiability & Sensitivity:** Intrinsic growth rate ($r_i$) dominates Day 15 volume sensitivity, whereas carrying capacity ($K = 5137.4~\text{mm}^3$) has wide bootstrap bounds due to ethical endpoint truncation prior to saturation.

All estimated kinetic parameters align closely with published glioblastoma xenograft benchmarks.

## Author

**Grau Serramitjana i Espunya** — Universitat Politècnica de Catalunya (UPC) — 2026