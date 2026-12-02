"""Synthetic vs real: does the soft-skill gain look the same in both datasets?

Runs the SAME matched ablation on the synthetic Kaggle-style dataset
(data/education_career_success.csv, N = 400) and on AMEO (N = 3,998):

  synthetic: base = academic (HS GPA, SAT, university GPA) + experiential (internships,
             projects, certifications) + field of study;  full = base + soft skills
             (Soft_Skills_Score, Networking_Score). Unlike the original synthetic Set C,
             field of study is in BOTH sets, so the contrast isolates soft skills.
  AMEO:      base = C (academic + context + aptitude);  full = C + Big Five.

For each: soft skills alone, 10x5 repeated CV paired deltas (Nadeau-Bengio), nested logit
LR test, and log-salary OLS delta R^2. Plus:

  1. Data diagnostics: duplicate rows/profiles, predictor-salary correlations, and how much
     of the predictors' variance one principal component explains (one-factor structure).
  2. Duplicate-aware CV for the synthetic data: identical feature profiles are kept on the
     same side of every split (StratifiedGroupKFold), removing train/test copies.
  3. Sample-size matched comparison: 200 random 400-student subsamples of AMEO run through
     the same comparison, to see whether the synthetic gain is just small-sample noise.

Usage (from ameo_src/):
    python synthetic_vs_real.py --ameo train.xlsx \
        --synthetic ../data/education_career_success.csv --out results/synthetic_vs_real
"""
import argparse
import json
from pathlib import Path
import platform
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold
from sklearn.svm import SVC
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ameo_pipeline import BIG5, SETS, load_data  # noqa: E402
from ameo_robustness import cv_scores, design_matrix, paired_deltas  # noqa: E402

SYN_ACADEMIC = ['High_School_GPA', 'SAT_Score', 'University_GPA']
SYN_EXPERIENTIAL = ['Internships_Completed', 'Projects_Completed', 'Certifications']
SYN_SOFT = ['Soft_Skills_Score', 'Networking_Score']
SYN_CAT = ['Field_of_Study']
# Registered in the shared SETS dict used by cv_scores, AFTER AMEO is loaded
# (load_data checks that every registered set's columns exist).
EXTRA_SETS = ({'SYN_base': (SYN_ACADEMIC + SYN_EXPERIENTIAL, SYN_CAT),
             'SYN_plus_soft': (SYN_ACADEMIC + SYN_EXPERIENTIAL + SYN_SOFT, SYN_CAT),
             'SYN_soft_only': (SYN_SOFT, []),
             'BigFive_only': (BIG5, [])})
DATASETS = {
    'synthetic': {'base': 'SYN_base', 'full': 'SYN_plus_soft', 'alone': 'SYN_soft_only',
                  'soft': SYN_SOFT, 'salary': 'Starting_Salary'},
    'AMEO': {'base': 'C_academic_context_assessments', 'full': 'C_plus_BigFive',
             'alone': 'BigFive_only', 'soft': BIG5, 'salary': 'Salary'},
}


def make_models(seed):
    """Return the three fixed classifiers (same settings as the AMEO analysis)."""
    return {'LogisticRegression': LogisticRegression(max_iter=3000, random_state=seed),
            'RandomForest': RandomForestClassifier(n_estimators=200, max_depth=5, n_jobs=1,
                                                   random_state=seed),
            'SVM_RBF': SVC(random_state=seed)}


def diagnostics(name, df, spec):
    """Structure diagnostics: duplicates, correlations with log salary, collinearity, first-PC share."""
    nums, cats = SETS[spec['full']]
    log_sal = np.log(df[spec['salary']])
    r = df[nums].corrwith(log_sal)
    Z = df[nums].apply(lambda c: (c - c.mean()) / c.std()).fillna(0).to_numpy()
    eig = np.sort(np.linalg.eigvalsh(np.cov(Z, rowvar=False)))[::-1]
    other = [c for c in nums if c not in spec['soft']]
    cross = df[other + spec['soft']].corr().loc[spec['soft'], other].abs().to_numpy().mean()
    # How much of each soft-skill measure is already explained by the other predictors?
    X_other, _ = design_matrix(df, other, cats)
    r2_soft = {c: float(sm.OLS(df[c].fillna(df[c].median()), X_other).fit().rsquared)
               for c in spec['soft']}
    return {'dataset': name, 'n': len(df),
            'distinct_predictor_profiles': int((~df[nums + cats].duplicated()).sum()),
            'rows_duplicating_another_profile': int(df[nums + cats].duplicated().sum()),
            'distinct_salary_values': int(df[spec['salary']].nunique()),
            'mean_abs_corr_predictors_vs_log_salary': float(r.abs().mean()),
            'max_abs_corr_predictor_vs_log_salary': float(r.abs().max()),
            'mean_abs_corr_soft_vs_log_salary': float(r[spec['soft']].abs().mean()),
            'mean_abs_corr_soft_vs_other_predictors': float(cross),
            'first_pc_share_of_predictor_variance': float(eig[0] / eig.sum()),
            'mean_r2_soft_explained_by_other_predictors': float(np.mean(list(r2_soft.values()))),
            'r2_soft_explained_by_other_predictors': json.dumps({k: round(v, 4)
                                                                 for k, v in r2_soft.items()})}


def ablation(name, df, y, spec, models, splitter, n_train, n_test, n_jobs, label):
    """Paired CV comparison of the base and full sets, plus the soft-skills-only AUC."""
    sets = [spec['alone'], spec['base'], spec['full']]
    sc = cv_scores(df, y, models, sets, splitter, lambda m: {'auc': 'roc_auc'}, n_jobs, label,
                   verbose=False)
    d = paired_deltas(sc, [(spec['base'], spec['full'])], n_train, n_test)
    d = d[d.metric == 'auc'].drop(columns=['metric', 'better_if', 'contrast', 'outcome'])
    alone = sc[sc.set == spec['alone']].groupby('model').auc.mean().rename('auc_soft_only')
    d = d.join(alone, on='model')
    d.insert(0, 'cv', label)
    d.insert(0, 'dataset', name)
    return d


def nested_tests(name, df, y, spec):
    """In-sample logit LR test and log-salary delta R2 for adding the soft-skill measures."""
    X_full, dropped = design_matrix(df, *SETS[spec['full']])
    soft = [c for c in X_full.columns if c in spec['soft']]
    X_base = X_full.drop(columns=soft)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rb = sm.Logit(y, X_base).fit(disp=0, maxiter=1000, method='bfgs')
        rf = sm.Logit(y, X_full).fit(disp=0, maxiter=1000, method='bfgs')
    lr = 2 * (rf.llf - rb.llf)
    log_sal = np.log(df[spec['salary']])
    ob = sm.OLS(log_sal, X_base).fit(cov_type='HC3')
    of = sm.OLS(log_sal, X_full).fit(cov_type='HC3')
    R = np.zeros((len(soft), X_full.shape[1]))
    for i, c in enumerate(soft):
        R[i, X_full.columns.get_loc(c)] = 1
    wald = of.wald_test(R, scalar=True, use_f=True)
    return {'dataset': name, 'soft_terms': len(soft), 'logit_lr_chi2': lr,
            'logit_p': stats.chi2.sf(lr, len(soft)),
            'delta_pseudo_r2': rf.prsquared - rb.prsquared,
            'pseudo_r2_base': rb.prsquared, 'pseudo_r2_full': rf.prsquared,
            'logit_converged': bool(rb.mle_retvals['converged'] and rf.mle_retvals['converged']),
            'log_salary_r2_base': ob.rsquared, 'log_salary_r2_full': of.rsquared,
            'log_salary_delta_r2': of.rsquared - ob.rsquared,
            'log_salary_wald_F_hc3': float(wald.statistic), 'log_salary_p': float(wald.pvalue),
            'controls_dropped': ';'.join(dropped)}


def ameo_subsamples(ameo, y, n_sub, draws, folds, repeats, seed, n_jobs):
    """Repeat the AMEO comparison on random class-stratified subsamples of n_sub students."""
    spec = DATASETS['AMEO']
    model = {'LogisticRegression': LogisticRegression(max_iter=3000, random_state=seed)}
    rng = np.random.default_rng(seed)
    rows = []
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    k_pos = int(round(n_sub * y.mean()))
    for d in range(draws):
        ix = np.concatenate([rng.choice(pos, k_pos, replace=False),
                             rng.choice(neg, n_sub - k_pos, replace=False)])
        sub, ys = ameo.iloc[ix].reset_index(drop=True), y.iloc[ix].reset_index(drop=True)
        splitter = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed + d)
        sc = cv_scores(sub, ys, model, [spec['base'], spec['full']], splitter,
                       lambda m: {'auc': 'roc_auc'}, n_jobs, 'sub', verbose=False)
        r = paired_deltas(sc, [(spec['base'], spec['full'])], n_sub - n_sub // folds,
                          n_sub // folds).iloc[0]
        rows.append({'draw': d, 'n': n_sub, 'auc_base': r.mean_without_big5,
                     'auc_delta': r.delta, 'p_corrected': r.p_corrected})
    return pd.DataFrame(rows)


def main():
    """Parse arguments, run the synthetic vs real comparison, and save its outputs."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ameo', required=True)
    parser.add_argument('--synthetic', required=True)
    parser.add_argument('--out', default='results/synthetic_vs_real')
    parser.add_argument('--ameo-threshold', type=float, default=300000)
    parser.add_argument('--synthetic-threshold', type=float, default=75000,
                        help='Cutoff used in the original synthetic pipeline (src/ablation_pipeline.py)')
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--subsample-draws', type=int, default=200)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-jobs', type=int, default=-1)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    seed, folds = args.seed, args.folds

    ameo, _ = load_data(args.ameo)
    SETS.update(EXTRA_SETS)
    syn = pd.read_csv(args.synthetic)
    data = {'synthetic': (syn, (syn.Starting_Salary >= args.synthetic_threshold).astype(int)),
            'AMEO': (ameo, (ameo.Salary >= args.ameo_threshold).astype(int))}
    # Median cutoffs too, so class balance is comparable (AMEO's 300k is ~its median).
    syn_median = float(syn.Starting_Salary.median())
    models = make_models(seed)

    print('\n1. Data diagnostics', flush=True)
    diag = pd.DataFrame([diagnostics(k, d, DATASETS[k]) for k, (d, _) in data.items()])
    diag.to_csv(out / 'data_diagnostics.csv', index=False)

    print('2. Matched ablation (random 10x5 CV)', flush=True)
    abl, tests = [], []
    for name, (df, y) in data.items():
        n = len(df)
        splitter = RepeatedStratifiedKFold(n_splits=folds, n_repeats=args.repeats, random_state=seed)
        abl.append(ablation(name, df, y, DATASETS[name], models, splitter, n - n // folds,
                            n // folds, args.n_jobs, 'random 10x5'))
        tests.append(nested_tests(name, df, y, DATASETS[name]))
    # Synthetic at its median cutoff, for class balance matched to AMEO.
    ys_med = (syn.Starting_Salary >= syn_median).astype(int)
    splitter = RepeatedStratifiedKFold(n_splits=folds, n_repeats=args.repeats, random_state=seed)
    abl.append(ablation('synthetic (median cutoff)', syn, ys_med, DATASETS['synthetic'], models,
                        splitter, len(syn) - len(syn) // folds, len(syn) // folds, args.n_jobs,
                        'random 10x5'))

    print('3. Duplicate-aware CV for synthetic data', flush=True)
    _, ys = data['synthetic']
    nums, cats = SETS['SYN_plus_soft']
    profile = syn[nums + cats].astype(str).agg('|'.join, axis=1)
    groups = pd.factorize(profile)[0]
    splits = []
    for r in range(args.repeats):
        splits.extend(StratifiedGroupKFold(n_splits=folds, shuffle=True,
                                           random_state=seed + r).split(syn, ys, groups))
    for tr, te in splits:
        assert not set(groups[tr]) & set(groups[te])
    m_te = int(np.mean([len(te) for _, te in splits]))
    abl.append(ablation('synthetic', syn, ys, DATASETS['synthetic'], models, splits,
                        len(syn) - m_te, m_te, args.n_jobs, 'duplicate-aware 10x5'))
    abl = pd.concat(abl, ignore_index=True).rename(columns={
        'mean_without_big5': 'auc_without_soft', 'mean_with_big5': 'auc_with_soft',
        'delta': 'auc_delta'})
    abl.to_csv(out / 'matched_ablation.csv', index=False)
    pd.DataFrame(tests).to_csv(out / 'nested_tests.csv', index=False)

    print(f'4. AMEO subsamples of N = {len(syn)} ({args.subsample_draws} draws)', flush=True)
    sub = ameo_subsamples(ameo, data['AMEO'][1], len(syn), args.subsample_draws, folds,
                          args.repeats, seed, args.n_jobs)
    sub.to_csv(out / 'ameo_n400_subsamples.csv', index=False)
    syn_lr = abl[(abl.dataset == 'synthetic') & (abl.cv == 'random 10x5')
                 & (abl.model == 'LogisticRegression')].iloc[0]
    sub_summary = {'n': len(syn), 'draws': len(sub), 'median_auc_delta': float(sub.auc_delta.median()),
                   'auc_delta_2.5pct': float(sub.auc_delta.quantile(.025)),
                   'auc_delta_97.5pct': float(sub.auc_delta.quantile(.975)),
                   'share_significant_gain': float(((sub.p_corrected < .05) & (sub.auc_delta > 0)).mean()),
                   'share_significant_loss': float(((sub.p_corrected < .05) & (sub.auc_delta < 0)).mean()),
                   'median_auc_base': float(sub.auc_base.median()),
                   'synthetic_lr_auc_delta': float(syn_lr.auc_delta),
                   'synthetic_lr_auc_base': float(syn_lr.auc_without_soft)}

    meta = {'synthetic_threshold': args.synthetic_threshold, 'synthetic_median': syn_median,
            'ameo_threshold': args.ameo_threshold,
            'positive_rates': {'synthetic': float(data['synthetic'][1].mean()),
                               'synthetic_median_cutoff': float(ys_med.mean()),
                               'AMEO': float(data['AMEO'][1].mean())},
            'synthetic_distinct_profiles': int(len(np.unique(groups))),
            'ameo_subsamples': sub_summary, 'cv': f'{args.repeats}x{folds}', 'seed': seed,
            'runtime_seconds': round(time.time() - start),
            'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                         'pandas': pd.__version__, 'sklearn': sklearn.__version__},
            'argv': sys.argv[1:]}
    (out / 'synthetic_vs_real_metadata.json').write_text(json.dumps(meta, indent=2))

    pd.set_option('display.width', 220)
    pd.set_option('display.float_format', '{:.4f}'.format)
    print('\n=== Data diagnostics ===')
    print(diag.T.to_string(header=False))
    print('\n=== Matched ablation: AUC with soft skills minus without ===')
    print(abl[['dataset', 'cv', 'model', 'auc_soft_only', 'auc_without_soft', 'auc_with_soft',
               'auc_delta', 'ci95_low', 'ci95_high', 'p_corrected']].to_string(index=False))
    print('\n=== Nested in-sample tests ===')
    print(pd.DataFrame(tests).drop(columns='controls_dropped').T.to_string(header=False))
    print('\n=== AMEO subsamples of N = 400 ===')
    print(json.dumps(sub_summary, indent=2))
    print(f'\nSaved to {out}  ({meta["runtime_seconds"]}s)')


if __name__ == '__main__':
    main()
