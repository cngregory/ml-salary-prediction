"""AMEO follow-up checks from Project Update II ("Understanding Our Results").

Companion to ameo_pipeline.py and ameo_robustness.py. Same cleaning, feature sets,
models and primary INR 300,000 cutoff. Three checks:

  1. Personality by itself: how well do the five Big Five scores alone classify
     salary? Repeated 10x5 stratified CV AUC compared with chance (0.5) and with
     the academic/context/assessment sets, plus a likelihood-ratio test of a
     Big-Five-only logit against an intercept-only model.
  2. Different colleges: train on some colleges, test on students from colleges
     never seen in training (StratifiedGroupKFold on CollegeID, 10 repeats x 5
     folds). Same paired with/without Big Five deltas as ameo_robustness.py.
  3. Does our method detect improvements? Semi-synthetic power check. We keep the
     real predictors, fit the C + Big Five logit, and simulate new salary labels
     with the Big Five effect set to a known multiple of the estimated effect
     (0 = no personality effect, 1 = the size we actually estimated). We then
     run the same detection methods (repeated-CV corrected t-test on AUC delta,
     and the nested likelihood-ratio test) and record how often each finds it.
     Multiplier 0 gives the false-positive rate.

Usage (from ameo_src/):
    python ameo_followup.py --data train.xlsx --out results/followup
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
from ameo_robustness import (PAIRS, PRIMARY_PAIR, corrected_ttest, cv_scores,  # noqa: E402
                             nested_designs, paired_deltas)

# Personality-only feature set. SETS is the shared dict used by cv_scores, so adding
# it here makes it available there without changing ameo_pipeline.py's main run.
SETS['BigFive_only'] = (BIG5, [])
ALONE_SETS = ['BigFive_only', 'A_academic', 'B_academic_context',
              'C_academic_context_assessments', 'C_plus_BigFive']


def make_models(seed):
    """Return the three fixed (untuned) classifiers used throughout the project."""
    return {'LogisticRegression': LogisticRegression(max_iter=3000, random_state=seed),
            'RandomForest': RandomForestClassifier(n_estimators=200, max_depth=5, n_jobs=1,
                                                   random_state=seed),
            'SVM_RBF': SVC(random_state=seed)}


def auc_only(model):
    """Scoring dict for cv_scores: ROC AUC only."""
    return {'auc': 'roc_auc'}


def personality_alone(df, y, models, splitter, n_train, n_test, n_jobs):
    """CV AUC of Big Five only and of sets A/B/C, plus an LR test of a Big-Five-only logit."""
    scores = cv_scores(df, y, models, ALONE_SETS, splitter, auc_only, n_jobs, 'personality_alone')
    rows = []
    for (model, s), g in scores.groupby(['model', 'set'], sort=False):
        mean, lo, hi, p = corrected_ttest(g.auc.to_numpy() - 0.5, n_train, n_test)
        rows.append({'model': model, 'set': s, 'mean_auc': g.auc.mean(),
                     'auc_ci95_low': 0.5 + lo, 'auc_ci95_high': 0.5 + hi,
                     'p_vs_chance_corrected': p, 'n_splits': len(g)})
    # Big-Five-only logit vs intercept only (all rows, no missing personality scores in AMEO).
    X = sm.add_constant(df[BIG5].apply(lambda c: (c - c.mean()) / c.std()))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fit = sm.Logit(y, X).fit(disp=0)
    lr = {'lr_chi2_vs_intercept': 2 * (fit.llf - fit.llnull), 'df': len(BIG5),
          'p_value': float(fit.llr_pvalue), 'mcfadden_pseudo_r2': float(fit.prsquared),
          'odds_ratio_per_sd': {c: float(np.exp(fit.params[c])) for c in BIG5},
          'p_value_wald': {c: float(fit.pvalues[c]) for c in BIG5}}
    return scores, pd.DataFrame(rows), lr


def college_splits(df, y, folds, repeats, seed):
    """Build 10x5 StratifiedGroupKFold splits on CollegeID so no college is in both train and test."""
    groups = df.CollegeID.to_numpy()
    splits = []
    for r in range(repeats):
        sgkf = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed + r)
        splits.extend(sgkf.split(df, y, groups))
    for tr, te in splits:  # sanity check: no college appears on both sides
        assert not set(groups[tr]) & set(groups[te])
    return splits


def power_check(df, y, multipliers, n_sims, folds, repeats, seed, n_jobs):
    """Semi-synthetic outcomes with a known Big Five effect; how often do we detect it?"""
    X_base, X_full, big5_cols, _ = nested_designs(df, PRIMARY_PAIR)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        real = sm.Logit(y, X_full).fit(disp=0, maxiter=500)
    eta_controls = X_base.to_numpy() @ real.params[X_base.columns].to_numpy()
    eta_big5 = X_full[big5_cols].to_numpy() @ real.params[big5_cols].to_numpy()
    model = {'LogisticRegression': LogisticRegression(max_iter=3000, random_state=seed)}
    rng = np.random.default_rng(seed)
    sims = []
    n = len(df)
    n_test = n // folds
    for m in multipliers:
        p_true = 1 / (1 + np.exp(-(eta_controls + m * eta_big5)))
        t0 = time.time()
        for s in range(n_sims):
            y_sim = pd.Series(rng.binomial(1, p_true), index=df.index)
            splitter = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats,
                                               random_state=seed + s)
            sc = cv_scores(df, y_sim, model, list(PRIMARY_PAIR), splitter, auc_only, n_jobs,
                           f'sim_m{m}', verbose=False)
            d = paired_deltas(sc, [PRIMARY_PAIR], n - n_test, n_test).iloc[0]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                rb = sm.Logit(y_sim, X_base).fit(disp=0, maxiter=500)
                rf = sm.Logit(y_sim, X_full).fit(disp=0, maxiter=500)
            lr = 2 * (rf.llf - rb.llf)
            sims.append({'multiplier': m, 'sim': s, 'positive_rate': y_sim.mean(),
                         'cv_auc_delta': d.delta, 'cv_p_corrected': d.p_corrected,
                         'cv_detected': bool(d.p_corrected < 0.05 and d.delta > 0),
                         'lr_chi2': lr, 'lr_p': stats.chi2.sf(lr, len(big5_cols)),
                         'lr_detected': bool(stats.chi2.sf(lr, len(big5_cols)) < 0.05)})
        print(f'  [power] multiplier {m}: {n_sims} sims ({time.time() - t0:.0f}s)', flush=True)
    sims = pd.DataFrame(sims)
    summary = sims.groupby('multiplier').agg(
        n_sims=('sim', 'size'), mean_cv_auc_delta=('cv_auc_delta', 'mean'),
        cv_detection_rate=('cv_detected', 'mean'), lr_detection_rate=('lr_detected', 'mean'),
        mean_lr_chi2=('lr_chi2', 'mean')).reset_index()
    # Binomial (Wilson) 95% intervals for the detection rates.
    for col in ['cv_detection_rate', 'lr_detection_rate']:
        k = summary[col] * summary.n_sims
        lo, hi = zip(*[wilson(int(round(a)), b) for a, b in zip(k, summary.n_sims)])
        summary[col + '_ci95_low'], summary[col + '_ci95_high'] = lo, hi
    return sims, summary


def wilson(k, n, z=1.96):
    """Wilson score 95% interval for k successes out of n trials."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def main():
    """Parse arguments, run the three follow-up checks, and save their outputs."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', required=True, help='Labeled Zenodo train.xlsx')
    parser.add_argument('--out', default='results/followup')
    parser.add_argument('--threshold-inr', type=float, default=300000)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--sims', type=int, default=200, help='Simulations per effect multiplier')
    parser.add_argument('--sim-repeats', type=int, default=3,
                        help='CV repeats inside each simulation (kept small for speed)')
    parser.add_argument('--multipliers', default='0,0.5,1,1.5,2,3')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-jobs', type=int, default=-1)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()

    df, _ = load_data(args.data)
    y = (df.Salary >= args.threshold_inr).astype(int)
    n = len(df)
    n_test = n // args.folds
    n_train = n - n_test
    models = make_models(args.seed)

    print('\n1. Personality by itself', flush=True)
    splitter = RepeatedStratifiedKFold(n_splits=args.folds, n_repeats=args.repeats,
                                       random_state=args.seed)
    alone_scores, alone, alone_lr = personality_alone(df, y, models, splitter, n_train, n_test,
                                                      args.n_jobs)
    alone_scores.to_csv(out / 'personality_alone_cv_scores.csv', index=False)
    alone.to_csv(out / 'personality_alone_auc.csv', index=False)
    (out / 'personality_alone_logit.json').write_text(json.dumps(alone_lr, indent=2))

    print('\n2. Train and test on different colleges', flush=True)
    splits = college_splits(df, y, args.folds, args.repeats, args.seed)
    sizes = np.array([len(te) for _, te in splits])
    all_sets = [s for pair in PAIRS for s in pair]
    college_scores = cv_scores(df, y, models, all_sets, splits,
                               lambda m: {'auc': 'roc_auc', 'f1': 'f1'}, args.n_jobs,
                               'college_disjoint')
    college_deltas = paired_deltas(college_scores, PAIRS, n - int(sizes.mean()), int(sizes.mean()))
    college_scores.to_csv(out / 'college_disjoint_cv_scores.csv', index=False)
    college_deltas.to_csv(out / 'college_disjoint_deltas.csv', index=False)

    print('\n3. Simulated personality effects (power check)', flush=True)
    multipliers = [float(x) for x in args.multipliers.split(',')]
    sims, power = power_check(df, y, multipliers, args.sims, args.folds, args.sim_repeats,
                              args.seed, args.n_jobs)
    sims.to_csv(out / 'power_simulations.csv', index=False)
    power.to_csv(out / 'power_summary.csv', index=False)

    meta = {'rows': n, 'threshold_inr': args.threshold_inr, 'seed': args.seed,
            'personality_alone_cv': f'{args.repeats}x{args.folds} repeated stratified',
            'college_disjoint_cv': f'{args.repeats}x{args.folds} StratifiedGroupKFold on CollegeID',
            'n_colleges': int(df.CollegeID.nunique()),
            'college_test_fold_size_mean': float(sizes.mean()),
            'power_sims_per_multiplier': args.sims, 'power_cv': f'{args.sim_repeats}x{args.folds}',
            'power_multipliers': multipliers,
            'power_note': 'multiplier scales the Big Five log-odds coefficients estimated in the '
                          'real C + Big Five logit; 1 = estimated effect, 0 = no effect',
            'runtime_seconds': round(time.time() - start),
            'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                         'pandas': pd.__version__, 'sklearn': sklearn.__version__},
            'argv': sys.argv[1:]}
    (out / 'followup_metadata.json').write_text(json.dumps(meta, indent=2))

    pd.set_option('display.width', 200)
    pd.set_option('display.float_format', '{:.4f}'.format)
    print('\n=== Personality alone: CV AUC ===')
    print(alone.to_string(index=False))
    print(f"Big-Five-only logit vs intercept: LR chi2 {alone_lr['lr_chi2_vs_intercept']:.2f}, "
          f"p = {alone_lr['p_value']:.3g}, pseudo-R2 {alone_lr['mcfadden_pseudo_r2']:.4f}")
    print('\n=== College-disjoint paired deltas (AUC) ===')
    print(college_deltas[college_deltas.metric == 'auc'][
        ['model', 'contrast', 'mean_without_big5', 'mean_with_big5', 'delta', 'ci95_low',
         'ci95_high', 'p_corrected', 'share_splits_improved']].to_string(index=False))
    print('\n=== Power check ===')
    print(power.to_string(index=False))
    print(f'\nSaved to {out}  ({meta["runtime_seconds"]}s)')


if __name__ == '__main__':
    main()
