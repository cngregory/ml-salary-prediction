# AMEO: Does Big Five personality add salary-prediction value?

Detailed notes on the AMEO scripts. **The main file of the project is
`../notebooks/AMEO_personality_salary.ipynb`**, which runs all of these scripts' analyses in
order. See the top-level `README.md` for setup. This analysis tests incremental predictive value
without assuming personality must help. Big Five personality is a related construct, not an
interchangeable measurement of all soft skills.

## Running the scripts directly

The labeled AMEO data (`train.xlsx`, from https://zenodo.org/records/45735) is already in this
folder. `test.xlsx` is the unlabeled challenge file and is not used. From `ameo_src/`, run the
scripts in this order (each writes to `results/`):

```bash
python -m pip install -r ../requirements.txt
python ameo_pipeline.py   --data train.xlsx --out results/ameo        # single 80/20 split (~1 min)
python ameo_robustness.py --data train.xlsx --out results/robustness  # repeated CV, cutoffs (~2 min)
python ameo_followup.py   --data train.xlsx --out results/followup    # alone, colleges, power (~7 min)
python ameo_extensions.py --data train.xlsx --out results/extensions  # subgroups, sample size (~40 min)
python synthetic_vs_real.py --ameo train.xlsx --synthetic ../data/education_career_success.csv \
       --out results/synthetic_vs_real                                # (~1.5 min)
python ameo_figures.py --results results --out results/figures       # figures from saved CSVs
```

Annual Salary is CTC in INR, not US dollars. INR 300,000 (3 lakh/year) is a fixed illustrative cutoff chosen before model fitting, not an optimized economic definition of high salary. Changing it changes the question. Do not tune the cutoff based on holdout scores. All displayed SVM scores are decision margins, not probabilities. Default model decision thresholds are used without holdout tuning.

## Comparisons

| Set | Predictors | Purpose |
| --- | --- | --- |
| A | 10th %, 12th %, college GPA | Academic reference |
| B | A + college tier, city tier, graduation year, degree, specialization, state | Academic and education context |
| B + Big Five | B + five personality scores | Personality gain without aptitude controls |
| C | B + English, Logical, Quant and optional technical/domain scores | Stronger non-personality reference |
| C + Big Five | C + five personality scores | Primary controlled personality comparison |

The decisive comparisons are **B + Big Five minus B** and **C + Big Five minus C**, for the same classifier and split. Field/specialization and all background variables stay fixed within each pair. AMEO does not provide equivalents of your synthetic internship/project/certification variables, so assessment scores are a distinct feature domain, not substitutes for work experience.

## Method and cleaning

- Logistic regression, depth-5 random forest (200 trees), and RBF SVM; fixed settings, no tuning.
- Shared 80/20 stratified split, seed 42; identical five training-only CV folds for every comparison.
- Imputation, numeric standardization, and categorical encoding are fit within each training fold. The holdout never fits preprocessing or selects the full-model family.
- Source spelling is preserved: `collegeGPA`, `nueroticism`, `openess_to_experience`. Common corrected spellings are accepted as aliases.
- Only optional assessment `-1` values become missing. Negative Big Five values remain valid standardized scores. No global `replace(-1, ...)` is used.
- Nonpositive/invalid salaries are excluded and counted. Academic scores <=0 are missing. GPA values >0 and <=10 are multiplied by ten, a documented approximation for mixed self-reported scales; original values are not overwritten in the source. This cannot make relative and absolute grading systems equivalent.
- Exact duplicate rows are removed; remaining missing or repeated IDs stop execution, preventing candidate overlap between partitions. Different IDs with similar profiles remain separate observations.
- Identifiers, job title, job city, joining/leaving dates, DOB and gender are excluded. College ID is excluded; institutional generalization is not established by this candidate-level split. College tier is a supplied aggregate assessment proxy, not a pure academic grade.
- Missingness indicators are included for numeric fields; optional test nonparticipation can carry information itself. Joint personality permutation also moves its missingness pattern.

## Output files

- `ablation_results.csv`: CV means/standard deviations and holdout F1, AUC, accuracy, balanced accuracy.
- `bigfive_paired_deltas.csv`: same-model personality gains and paired class-stratified bootstrap 95% percentile intervals (1,000 draws).
- `cv_fold_scores.csv`: paired fold results; fold standard deviations are descriptive, not confidence intervals or independent-sample tests.
- `group_permutation_importance.csv`: holdout AUC loss when groups are jointly shuffled, plus individual personality traits. Larger positive loss means the fitted model relied more on that group. Negative values are possible. Permutation standard deviation is not a sampling confidence interval.
- `holdout_predictions.csv`: IDs, annual salaries, predictions, scores, FP/FN flags for error review.
- `split_manifest.csv`: reproducible candidate partitions.
- `run_metadata.json`: source hash, cleaning/missingness counts, cutoff, versions, class balance, majority-class dummy baseline and selected full-model family.

Group importance is measured for the full-model family with highest **training CV AUC**. It is not Gini importance and is not a percentage of salary explained. Group sizes differ, correlated predictors can substitute for one another, and group importances do not add up to 100%.

## Reading the result

Start with C + Big Five minus C. Positive F1/AUC deltas mean personality improved these predictions. If a bootstrap interval crosses zero, this holdout does not clearly distinguish improvement from deterioration. Intervals condition on this split and these fitted models; they do not capture retraining or model-selection uncertainty and are not multiple-comparison-adjusted tests. All holdout comparisons are exploratory; avoid repeatedly changing models after inspecting them.

A useful report sentence is: “Adding Big Five scores changed holdout AUC by ___ and F1 by ___ relative to the same model with academic, context, and assessment features.” This measures association and predictive utility, not a causal salary effect. AMEO surveyed AMCAT takers about employment outcomes; response selection and unmeasured variables limit generalization. It is an Indian engineering-graduate sample, not evidence about all graduates or today's US salaries.

Do not compare raw Gini percentages against the synthetic model to claim personality matters more in one population. Compare matched ablation gains, use comparable importance methods, and describe dataset/measurement differences. A continuous log-salary regression sensitivity analysis and college-disjoint validation would strengthen follow-up work; this script keeps classification aligned with your existing project.

## Corrections to the synthetic write-up

- Your Set C jointly adds soft skills, networking AND field of study. Existing gains do not isolate personality or soft skills alone.
- 0.9615 to 0.9714 is **0.99 percentage points** of F1 (about 1.03% relative).
- Identical observed predictors with different salary labels do not prove generator noise. They can reflect omitted predictors or stochastic outcomes. Call these inconsistent observed outcomes unless generation rules confirm noise.
- A strong academic baseline is a reference point, not a predictive ceiling.

## Verified run

`verified_run/` contains outputs generated here using the original Zenodo train.xlsx and the default cutoff/seed. This is a completed exploratory run, not a forecast that personality should improve performance. To reproduce, use the source hash and package versions in run_metadata.json. No raw workbook is bundled. The source data dictionary was inspected to verify annual CTC units, mixed GPA scales, personality standardization, and optional assessment missing codes.

Source: Nisar, Srikant, Aggarwal. AMEO – Aspiring Minds' Employment Outcomes 2015. DOI: https://doi.org/10.5281/zenodo.45735

## Robustness checks (`ameo_robustness.py`)

Run after the main pipeline (about 2 minutes):

```bash
python ameo_robustness.py --data train.xlsx --out results/robustness
```

It reuses the same cleaning and feature sets and writes to `results/robustness/`:

- `repeated_cv_deltas.csv`: 10x5 repeated CV on all rows. Paired (with Big Five minus without) deltas for AUC, F1, log-loss and Brier score, tested with the Nadeau-Bengio corrected resampled t-test. For log-loss, Brier and MAE, negative deltas mean improvement.
- `nested_logit_tests.csv`: likelihood-ratio test of the 5 Big Five terms in an unpenalized logistic regression, plus ΔAIC, ΔBIC and Δ McFadden pseudo-R².
- `bigfive_odds_ratios.csv`: odds ratio per 1 SD of each trait in the C + Big Five logit, for each cutoff.
- Cutoff sensitivity: INR 300k (the sample median) is the primary cutoff. The quantile cutoffs (not bottom 25%, top 25%, top 10%) are pre-declared alternatives and are not tuned.
- `log_salary_nested_tests.csv` and `bigfive_log_salary_coefs.csv`: continuous log(CTC) outcome. Gives ΔR², a joint Wald test with HC3 robust standard errors, and % salary change per 1 SD of each trait.

The inference design pools categories with fewer than 30 rows and drops binary columns with fewer than 30 ones. It also drops near-collinear controls (R² > 0.99); in AMEO, `Degree = mca` and Specialization "computer application" differ by one person. The dropped columns are listed in the output, and none of them is a Big Five trait.

## Follow-up checks (`ameo_followup.py`) and figures (`ameo_figures.py`)

These are the three checks from Project Update II. Run them after the robustness script; they take about 7.5 minutes:

```bash
python ameo_followup.py --data train.xlsx --out results/followup
python ameo_figures.py --results results --out results/figures
```

`ameo_followup.py` writes the following to `results/followup/`:

- `personality_alone_auc.csv` and `personality_alone_logit.json`: Big Five only versus chance and versus sets A, B and C, using 10x5 CV, plus a likelihood-ratio test of the Big-Five-only logit.
- `college_disjoint_deltas.csv`: the same paired with/without Big Five deltas, but using StratifiedGroupKFold on `CollegeID`, so test students always come from colleges not seen in training.
- `power_summary.csv` and `power_simulations.csv`: a semi-synthetic power check. Labels are simulated from the fitted C + Big Five logit with the Big Five effect scaled by 0 to 3, and the file records how often the CV AUC test and the LR test detect it. Multiplier 0 gives the false-positive rate.

## Extensions (`ameo_extensions.py`)

These cover who personality matters for, and how large a sample would be needed. The subgroup part takes about 20 seconds and the sample-size part about 40 minutes. Use `--skip-subgroups` or `--skip-sample-size` to run one part only.

```bash
python ameo_extensions.py --data train.xlsx --out results/extensions
```

- `subgroup_cv_deltas.csv`: the C + Big Five vs C comparison within college tier and within specialization family (CS/IT, Electronics/Electrical, Other). The family mapping is saved in `extensions_metadata.json`.
- `subgroup_interaction_tests.csv`: the direct test of whether the Big Five effect differs between subgroups, using a logit LR test and a log-salary HC3 Wald test on the Big Five × subgroup terms.
- `subgroup_trait_effects.csv`: the % salary change per SD of each trait within each subgroup.
- `sample_size_power.csv` and `sample_size_simulations.csv`: detection rates at N = 2,000 to 25,000, with the true effect at its estimated size and with no effect. `extensions_metadata.json` reports the interpolated N needed for 80% CV power.

## Synthetic vs real (`synthetic_vs_real.py`)

This takes about 1.5 minutes:

```bash
python synthetic_vs_real.py --ameo train.xlsx --synthetic ../data/education_career_success.csv --out results/synthetic_vs_real
```

It runs the same matched with/without comparison on the synthetic dataset (academic + experiential + field of study, with and without Soft_Skills_Score and Networking_Score) and on AMEO (C, with and without the Big Five).

- `data_diagnostics.csv`: duplicate profiles, correlations with log salary, the R² of each soft-skill measure on the other predictors, and the first principal component share.
- `matched_ablation.csv`: 10x5 CV deltas for random CV, the synthetic median cutoff, and synthetic duplicate-aware CV, where identical profiles are kept on the same side of every split.
- `nested_tests.csv`: the in-sample logit LR test and log-salary ΔR² for each dataset.
- `ameo_n400_subsamples.csv`: 200 class-stratified AMEO subsamples of 400 students, to match the synthetic sample size.

`ameo_figures.py` only reads the saved CSVs and writes `fig1` to `fig9` to `results/figures/`. `REPORT_DRAFT.md` contains the methods, results and limitations write-up based on these outputs.
