# Academic Baselines vs. Behavioral Add-Ons: Feature Ablation Across Career Outcome Datasets

Caitlin Gregory, Daniela Gutierrez and Yara Salamah. CS 5361 Machine Learning, UTEP, Fall 2026.

**Question.** Do Big Five personality scores improve early-career salary classification beyond
academic grades, educational background and aptitude scores?

**Answer.** Hardly at all. On AMEO (3,998 Indian engineering graduates), adding the Big Five
changes cross-validated AUC by +0.001 for logistic regression and the random forest, and by
−0.005 for the RBF SVM. The traits are statistically associated with salary, but grades,
education context and aptitude scores already capture nearly all of their predictive value.

## Main file

**[`notebooks/AMEO_personality_salary.ipynb`](notebooks/AMEO_personality_salary.ipynb)** runs
the whole project top to bottom and explains each step. Its outputs are saved in the file, so it
can be read without running it.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cngregory/ml-salary-prediction/blob/main/notebooks/AMEO_personality_salary.ipynb)

- **In Colab:** open the link and choose *Runtime → Run all*. The notebook downloads this
  repository (code and data) by itself. A full run takes roughly 30–40 minutes on a free
  runtime.
- **Locally:** install the requirements (below), open the notebook from the repository and run
  all cells. This takes about 5 minutes on a laptop.
- **The two large simulations** (power check and sample size) take hours on free Colab, so by
  default they load saved results. Set `RUN_SIMULATIONS = True` in the settings cell to rerun
  them.
- **Reproducibility check:** the notebook's last section compares every table it recomputes
  with the saved results in `ameo_src/results/`.

## Contents

| Notebook part | What it does | Code |
| --- | --- | --- |
| Part I | Original pipeline on the synthetic dataset: academic baseline, feature ablation, error analysis | `src/` |
| Part II | AMEO: single split, error analysis, matched 10×5 CV comparison, salary cutoffs, in-sample tests, personality alone, unseen colleges, power simulation, subgroups, sample size | `ameo_src/ameo_pipeline.py`, `ameo_robustness.py`, `ameo_followup.py`, `ameo_extensions.py` |
| Part III | Matched comparison of the synthetic and real data | `ameo_src/synthetic_vs_real.py` |
| Figures | The nine report figures | `ameo_src/ameo_figures.py` |

```
notebooks/AMEO_personality_salary.ipynb   main file
src/                                      original synthetic-data scripts
ameo_src/                                 AMEO analysis scripts (imported by the notebook)
ameo_src/results/                         saved outputs (CSV/JSON) and figures
ameo_src/README.md                        detailed method notes and per-script commands
ameo_src/REPORT_DRAFT.md                  methods, results and limitations write-up
data/education_career_success.csv         synthetic dataset
ameo_src/train.xlsx                       AMEO 2015 labeled data
requirements.txt / requirements-lock.txt  minimum versions / exact versions used
```

Every script can also be run on its own from `ameo_src/`. The commands are in
`ameo_src/README.md`.

## Prerequisites

- **Non-standard prerequisite:** `statsmodels`, used for the likelihood-ratio and robust
  regression tests. It is missing from some Python installs; the notebook installs it
  automatically on Colab.
- **Everything else is standard:** numpy, pandas, scikit-learn, scipy, matplotlib and openpyxl
  (openpyxl reads the AMEO `.xlsx` file).
- **No extra downloads:** both datasets are included in the repository and the zip.

Python 3.10 or newer. Install everything with:

```bash
python -m pip install -r requirements.txt
```

`requirements-lock.txt` lists the exact versions that produced the saved results. Colab already
has everything except possibly `statsmodels`, which the notebook installs itself. Nothing else is
needed: no GPU, API keys or downloads beyond this repository.

## Reproducibility

- **Fixed seeds:** every split and model uses seed 42.
- **No tuning:** hyperparameters are fixed and never tuned on test data.
- **No leakage:** imputation, scaling and encoding are fit inside each training fold.
- **Verified rerun:** rerunning the notebook with the versions in `requirements-lock.txt`
  reproduces the saved results exactly (maximum difference 0).

## Data sources

- **AMEO 2015:** Aggarwal, V., Srikant, S., Nisar, H. *AMEO 2015: A dataset comprising AMCAT
  test scores, biodata details and employment outcomes of job seekers.* CODS 2016.
  [doi:10.5281/zenodo.45735](https://doi.org/10.5281/zenodo.45735).
- **Synthetic data:** *Education and Career Success* (Kaggle-style synthetic dataset), in
  `data/education_career_success.csv`.
