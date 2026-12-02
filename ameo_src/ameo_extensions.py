"""AMEO extensions: who personality matters for, and how much data you would need.

Companion to ameo_pipeline.py, ameo_robustness.py and ameo_followup.py. Same cleaning,
feature sets, models and primary INR 300,000 cutoff.

  1. Subgroups. Repeat the C + Big Five vs C comparison separately within college tier
     (1 vs 2) and within specialization family (CS/IT, Electronics/Electrical, Other).
     Per-subgroup results are descriptive: a subgroup being "significant" while another is
     not does NOT show that the effect differs. The direct test of a difference is an
     interaction test: does adding Big Five x subgroup terms to the C + Big Five model
     improve fit (logit likelihood-ratio test; log-salary OLS with an HC3 robust Wald test)?
  2. Sample size. Repeat the semi-synthetic power check from ameo_followup.py at larger
     sample sizes. Predictor rows are resampled with replacement to N students, and new
     labels are drawn from the fitted C + Big Five logit with the Big Five effect at its
     estimated size (multiplier 1) or switched off (multiplier 0, false-positive check).
     We record how often the out-of-sample CV AUC test and the in-sample LR test detect it,
     and interpolate the N at which the CV test reaches 80% power.

Usage (from ameo_src/):
    python ameo_extensions.py --data train.xlsx --out results/extensions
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
from sklearn.model_selection import RepeatedStratifiedKFold
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ameo_pipeline import BIG5, load_data  # noqa: E402
from ameo_robustness import (PRIMARY_PAIR, cv_scores, design_matrix,  # noqa: E402
                             nested_designs, paired_deltas)
from ameo_followup import wilson  # noqa: E402

CS_IT = {'computer science & engineering', 'information technology', 'computer engineering',
         'computer application', 'computer science and technology',
         'information science engineering', 'information science', 'computer networking',
         'computer and communication engineering', 'information & communication technology'}


def spec_family(s):
    """Map a specialization name to CS/IT, Electronics/Electrical or Other branches."""
    if s in CS_IT:
        return 'CS/IT'
    if isinstance(s, str) and ('electr' in s or 'telecom' in s or 'instrument' in s):
        return 'Electronics/Electrical'
    return 'Other branches'


def subgroup_cv(df, y, groups, models, folds, repeats, seed, n_jobs, label):
    """Run the paired C vs C + Big Five CV comparison separately inside each subgroup."""
    rows = []
    for g in sorted(groups.dropna().unique()):
        mask = (groups == g).to_numpy()
        sub, ysub = df.loc[mask].reset_index(drop=True), y.loc[mask].reset_index(drop=True)
        n, pos = len(sub), int(ysub.sum())
        splitter = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
        sc = cv_scores(sub, ysub, models, list(PRIMARY_PAIR), splitter,
                       lambda m: {'auc': 'roc_auc'}, n_jobs, label, verbose=False)
        d = paired_deltas(sc, [PRIMARY_PAIR], n - n // folds, n // folds)
        d = d[d.metric == 'auc'].drop(columns=['outcome', 'metric', 'better_if'])
        d.insert(0, 'subgroup', g)
        d.insert(0, 'grouping', label)
        d.insert(2, 'n', n)
        d.insert(3, 'positive_rate', pos / n)
        rows.append(d)
        print(f'  [{label}] {g}: n={n}, positive rate {pos / n:.2f}', flush=True)
    return pd.concat(rows, ignore_index=True)


def interaction_tests(df, y, log_salary, groups, label):
    """Does the Big Five effect differ across subgroups? Nested test of Big5 x group terms."""
    X_full, dropped = design_matrix(df, *_full_set())
    big5 = [c for c in X_full.columns if c in BIG5]
    levels = sorted(groups.unique())
    ref = groups.value_counts().idxmax()
    inter = {}
    for lvl in levels:
        if lvl == ref:
            continue
        ind = (groups == lvl).astype(float).to_numpy()
        tag = str(lvl).replace(' ', '_').replace('/', '_')
        inter[f'group_{tag}'] = ind
        for t in big5:
            inter[f'{t}_x_{tag}'] = X_full[t].to_numpy() * ind
    inter = pd.DataFrame(inter, index=X_full.index)
    # Main effect of the subgroup: keep it unless an equivalent control is already present.
    main_cols = [c for c in inter.columns if c.startswith('group_')]
    X_int = pd.concat([X_full, inter], axis=1)
    for c in main_cols:
        A = X_full.to_numpy()
        v = X_int[c].to_numpy()
        resid = v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
        if resid.var() / max(v.var(), 1e-12) < 1e-2:   # already explained by controls
            X_int = X_int.drop(columns=c)
    X_base = X_int.drop(columns=[c for c in inter.columns if '_x_' in c])
    k = X_int.shape[1] - X_base.shape[1]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rb = sm.Logit(y, X_base).fit(disp=0, maxiter=1000)
        rf = sm.Logit(y, X_int).fit(disp=0, maxiter=1000)
    lr = 2 * (rf.llf - rb.llf)
    ols = sm.OLS(log_salary, X_int).fit(cov_type='HC3')
    R = np.zeros((k, X_int.shape[1]))
    for i, c in enumerate([c for c in X_int.columns if '_x_' in c]):
        R[i, X_int.columns.get_loc(c)] = 1
    wald = ols.wald_test(R, scalar=True, use_f=True)
    test = {'grouping': label, 'reference_group': ref, 'interaction_terms': k,
            'logit_lr_chi2': lr, 'logit_p': stats.chi2.sf(lr, k),
            'logit_delta_aic': rf.aic - rb.aic, 'logit_delta_bic': rf.bic - rb.bic,
            'logit_converged': bool(rb.mle_retvals['converged'] and rf.mle_retvals['converged']),
            'log_salary_wald_F_hc3': float(wald.statistic), 'log_salary_p': float(wald.pvalue),
            'controls_dropped': ';'.join(dropped)}
    # Per-group Big Five effect on log salary (% per SD) implied by the interaction model.
    eff = []
    cov = ols.cov_params()
    for lvl in levels:
        tag = str(lvl).replace(' ', '_').replace('/', '_')
        for t in big5:
            terms = [t] + ([f'{t}_x_{tag}'] if lvl != ref else [])
            b = sum(ols.params[c] for c in terms)
            se = np.sqrt(sum(cov.loc[a, c] for a in terms for c in terms))
            eff.append({'grouping': label, 'subgroup': lvl, 'trait': t,
                        'pct_salary_change_per_sd': 100 * np.expm1(b),
                        'pct_ci95_low': 100 * np.expm1(b - 1.96 * se),
                        'pct_ci95_high': 100 * np.expm1(b + 1.96 * se),
                        'n': int((groups == lvl).sum())})
    return test, eff


def _full_set():
    """Return the (numeric, categorical) columns of the C + Big Five feature set."""
    from ameo_pipeline import SETS
    return SETS[PRIMARY_PAIR[1]]


def sample_size_power(df, y, sizes, multipliers, n_sims, folds, repeats, seed, n_jobs):
    """Simulate labels at several sample sizes and record how often each test detects the Big Five effect."""
    X_base, X_full, big5_cols, _ = nested_designs(df, PRIMARY_PAIR)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        real = sm.Logit(y, X_full).fit(disp=0, maxiter=500)
    eta_controls = X_base.to_numpy() @ real.params[X_base.columns].to_numpy()
    eta_big5 = X_full[big5_cols].to_numpy() @ real.params[big5_cols].to_numpy()
    model = {'LogisticRegression': LogisticRegression(max_iter=3000, random_state=seed)}
    rng = np.random.default_rng(seed)
    sims = []
    for N in sizes:
        for m in multipliers:
            t0 = time.time()
            for s in range(n_sims):
                # Resample real predictor rows; labels are freshly simulated, so duplicated
                # rows carry independent outcomes and no label leaks across CV folds.
                ix = rng.choice(len(df), N, replace=True)
                sub = df.iloc[ix].reset_index(drop=True)
                p_true = 1 / (1 + np.exp(-(eta_controls[ix] + m * eta_big5[ix])))
                y_sim = pd.Series(rng.binomial(1, p_true))
                splitter = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats,
                                                   random_state=seed + s)
                sc = cv_scores(sub, y_sim, model, list(PRIMARY_PAIR), splitter,
                               lambda _: {'auc': 'roc_auc'}, n_jobs, f'n{N}', verbose=False)
                d = paired_deltas(sc, [PRIMARY_PAIR], N - N // folds, N // folds).iloc[0]
                Xb = X_base.iloc[ix].reset_index(drop=True)
                Xf = X_full.iloc[ix].reset_index(drop=True)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    rb = sm.Logit(y_sim, Xb).fit(disp=0, maxiter=500)
                    rf = sm.Logit(y_sim, Xf).fit(disp=0, maxiter=500)
                lr_p = stats.chi2.sf(2 * (rf.llf - rb.llf), len(big5_cols))
                sims.append({'n': N, 'multiplier': m, 'sim': s, 'cv_auc_delta': d.delta,
                             'cv_p_corrected': d.p_corrected,
                             'cv_detected': bool(d.p_corrected < 0.05 and d.delta > 0),
                             'lr_p': lr_p, 'lr_detected': bool(lr_p < 0.05)})
            print(f'  [sample size] N={N}, multiplier {m}: {n_sims} sims '
                  f'({time.time() - t0:.0f}s)', flush=True)
    sims = pd.DataFrame(sims)
    summary = sims.groupby(['n', 'multiplier']).agg(
        n_sims=('sim', 'size'), mean_cv_auc_delta=('cv_auc_delta', 'mean'),
        cv_detection_rate=('cv_detected', 'mean'),
        lr_detection_rate=('lr_detected', 'mean')).reset_index()
    for col in ['cv_detection_rate', 'lr_detection_rate']:
        lo, hi = zip(*[wilson(int(round(r * k)), k)
                       for r, k in zip(summary[col], summary.n_sims)])
        summary[col + '_ci95_low'], summary[col + '_ci95_high'] = lo, hi
    return sims, summary


def n_for_power(summary, target=0.8, col='cv_detection_rate'):
    """Interpolate (on log N) the sample size where detection first reaches target."""
    s = summary[summary.multiplier == 1].sort_values('n')
    ns, pw = s.n.to_numpy(), s[col].to_numpy()
    if pw[0] >= target:
        return f'<= {ns[0]}'
    for i in range(1, len(ns)):
        if pw[i] >= target:
            f = (target - pw[i - 1]) / (pw[i] - pw[i - 1])
            return int(round(np.exp(np.log(ns[i - 1]) + f * (np.log(ns[i]) - np.log(ns[i - 1])))))
    return f'> {ns[-1]}'


def main():
    """Parse arguments, run the subgroup and sample-size analyses, and save their outputs."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', required=True, help='Labeled Zenodo train.xlsx')
    parser.add_argument('--out', default='results/extensions')
    parser.add_argument('--threshold-inr', type=float, default=300000)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--sizes', default='2000,4000,6000,8000,10000,15000,25000')
    parser.add_argument('--multipliers', default='0,1')
    parser.add_argument('--sims', type=int, default=200)
    parser.add_argument('--sim-repeats', type=int, default=3)
    parser.add_argument('--skip-subgroups', action='store_true')
    parser.add_argument('--skip-sample-size', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-jobs', type=int, default=-1)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    df, _ = load_data(args.data)
    y = (df.Salary >= args.threshold_inr).astype(int)
    meta = {'rows': len(df), 'threshold_inr': args.threshold_inr, 'seed': args.seed}
    pd.set_option('display.width', 200)
    pd.set_option('display.float_format', '{:.4f}'.format)

    if not args.skip_subgroups:
        print('\n1. Who personality matters for', flush=True)
        groupings = {'college_tier': df.CollegeTier.map(lambda t: f'Tier {int(t)}'),
                     'specialization': df.Specialization.map(spec_family)}
        models = {'LogisticRegression': LogisticRegression(max_iter=3000, random_state=args.seed),
                  'RandomForest': RandomForestClassifier(n_estimators=200, max_depth=5, n_jobs=1,
                                                         random_state=args.seed)}
        cv_rows, tests, effects = [], [], []
        for label, groups in groupings.items():
            cv_rows.append(subgroup_cv(df, y, groups, models, args.folds, args.repeats,
                                       args.seed, args.n_jobs, label))
            t, e = interaction_tests(df, y, np.log(df.Salary), groups, label)
            tests.append(t)
            effects.extend(e)
        sub_cv = pd.concat(cv_rows, ignore_index=True)
        sub_cv.to_csv(out / 'subgroup_cv_deltas.csv', index=False)
        pd.DataFrame(tests).to_csv(out / 'subgroup_interaction_tests.csv', index=False)
        pd.DataFrame(effects).to_csv(out / 'subgroup_trait_effects.csv', index=False)
        meta['subgroups'] = {k: v.value_counts().to_dict() for k, v in groupings.items()}
        meta['specialization_families'] = {
            fam: sorted(df.Specialization[df.Specialization.map(spec_family) == fam].dropna().unique())
            for fam in ['CS/IT', 'Electronics/Electrical', 'Other branches']}
        print('\n=== Subgroup CV: C + Big Five minus C, AUC ===')
        print(sub_cv[['grouping', 'subgroup', 'model', 'n', 'positive_rate', 'mean_without_big5',
                      'delta', 'ci95_low', 'ci95_high', 'p_corrected']].to_string(index=False))
        print('\n=== Does the Big Five effect differ by subgroup? (interaction tests) ===')
        print(pd.DataFrame(tests).drop(columns='controls_dropped').to_string(index=False))

    if not args.skip_sample_size:
        print('\n2. How large a sample is needed', flush=True)
        sizes = [int(x) for x in args.sizes.split(',')]
        mults = [float(x) for x in args.multipliers.split(',')]
        sims, power = sample_size_power(df, y, sizes, mults, args.sims, args.folds,
                                        args.sim_repeats, args.seed, args.n_jobs)
        sims.to_csv(out / 'sample_size_simulations.csv', index=False)
        power.to_csv(out / 'sample_size_power.csv', index=False)
        meta['sample_size'] = {'sizes': sizes, 'multipliers': mults, 'sims': args.sims,
                               'cv': f'{args.sim_repeats}x{args.folds}',
                               'n_for_80pct_cv_power': n_for_power(power),
                               'n_for_80pct_lr_power': n_for_power(power, col='lr_detection_rate')}
        print('\n=== Detection rate by sample size ===')
        print(power.to_string(index=False))
        print(f"N for 80% CV power at the estimated effect: {meta['sample_size']['n_for_80pct_cv_power']}")

    meta.update({'runtime_seconds': round(time.time() - start),
                 'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                              'pandas': pd.__version__, 'sklearn': sklearn.__version__},
                 'argv': sys.argv[1:]})
    meta_path = out / 'extensions_metadata.json'
    old = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta_path.write_text(json.dumps({**old, **meta}, indent=2, default=str))
    print(f'\nSaved to {out}  ({meta["runtime_seconds"]}s)')


if __name__ == '__main__':
    main()
