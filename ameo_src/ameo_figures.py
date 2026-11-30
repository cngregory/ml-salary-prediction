"""Report figures from the saved AMEO result CSVs (no model fitting).

Run after ameo_robustness.py and ameo_followup.py (from ameo_src/):
    python ameo_figures.py --results results --out results/figures
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# Validated categorical slots (light mode), text inks and recessive grid.
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
INK, INK2, GRID = '#191919', '#666666', '#e5e5e5'
MODEL_LABEL = {'LogisticRegression': 'Logistic regression', 'RandomForest': 'Random forest',
               'SVM_RBF': 'RBF SVM'}
SET_LABEL = {'BigFive_only': 'Big Five only', 'A_academic': 'A: academic',
             'B_academic_context': 'B: + education context',
             'C_academic_context_assessments': 'C: + aptitude scores',
             'C_plus_BigFive': 'C + Big Five'}
CONTRAST_LABEL = {'B_plus_BigFive minus B_academic_context': 'B + Big Five vs B',
                  'C_plus_BigFive minus C_academic_context_assessments': 'C + Big Five vs C'}
TRAIT_LABEL = {'conscientiousness': 'Conscientiousness', 'agreeableness': 'Agreeableness',
               'extraversion': 'Extraversion', 'nueroticism': 'Neuroticism',
               'openess_to_experience': 'Openness'}

plt.rcParams.update({
    'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': INK2,
    'xtick.color': INK2, 'ytick.color': INK, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
    'axes.axisbelow': True, 'axes.titleweight': 'bold', 'axes.titlesize': 11,
    'axes.titlelocation': 'left', 'legend.frameon': False, 'savefig.dpi': 200,
    'savefig.bbox': 'tight', 'figure.facecolor': 'white'})


def zero_line(ax, x=0):
    ax.axvline(x, color=INK2, lw=1, zorder=1)


def interval_rows(ax, rows, colors, labels, offsets):
    """Dot + 95% interval per row; several series per row via vertical offsets."""
    for series, (color, label, off) in enumerate(zip(colors, labels, offsets)):
        sub = rows[rows.series == series]
        ax.hlines(sub.y + off, sub.lo, sub.hi, color=color, lw=2, zorder=2)
        ax.plot(sub.delta, sub.y + off, 'o', ms=7, color=color, mec='white', mew=1.5,
                zorder=3, label=label)


def fig_auc_deltas(res, out):
    """Random-candidate vs college-disjoint CV: Big Five AUC gain, both contrasts, all models."""
    rnd = pd.read_csv(res / 'robustness' / 'repeated_cv_deltas.csv')
    rnd = rnd[(rnd.outcome == 'ge_300000_primary') & (rnd.metric == 'auc')]
    col = pd.read_csv(res / 'followup' / 'college_disjoint_deltas.csv')
    col = col[col.metric == 'auc']
    models = list(MODEL_LABEL)
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.8), sharex=True)
    for ax, (contrast, title) in zip(axes, CONTRAST_LABEL.items()):
        rows = []
        for series, d in enumerate([rnd, col]):
            for y, m in enumerate(models):
                r = d[(d.contrast == contrast) & (d.model == m)].iloc[0]
                rows.append({'series': series, 'y': len(models) - 1 - y, 'delta': r.delta,
                             'lo': r.ci95_low, 'hi': r.ci95_high})
        zero_line(ax)
        interval_rows(ax, pd.DataFrame(rows), [BLUE, ORANGE],
                      ['Random students (10×5 CV)', 'Unseen colleges (10×5 grouped CV)'],
                      [0.15, -0.15])
        ax.set_yticks(range(len(models))[::-1], [MODEL_LABEL[m] for m in models])
        ax.set_ylim(-0.6, len(models) - 0.4)
        ax.grid(axis='y', visible=False)
        ax.set_title(title, fontsize=10)
    fig.suptitle('Adding personality barely moves AUC, including for unseen colleges',
                 x=0.02, ha='left', fontweight='bold', fontsize=11)
    axes[1].set_xlabel('Change in AUC from adding Big Five (95% corrected CI)')
    axes[1].legend(loc='upper left', bbox_to_anchor=(0, -0.35), ncol=2)
    fig.tight_layout()
    fig.savefig(out / 'fig1_bigfive_auc_deltas.png')
    plt.close(fig)


def fig_personality_alone(res, out):
    d = pd.read_csv(res / 'followup' / 'personality_alone_auc.csv')
    d = d[d.model == 'LogisticRegression'].set_index('set').loc[list(SET_LABEL)]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    y = range(len(d))[::-1]
    ax.barh(list(y), d.mean_auc - 0.5, left=0.5, height=0.55, color=BLUE, zorder=2)
    ax.errorbar(d.mean_auc, list(y), xerr=[d.mean_auc - d.auc_ci95_low,
                                           d.auc_ci95_high - d.mean_auc],
                fmt='none', ecolor=INK, elinewidth=1.2, capsize=3, zorder=3)
    for yi, v, hi in zip(y, d.mean_auc, d.auc_ci95_high):
        ax.text(hi + 0.006, yi, f'{v:.3f}', va='center', color=INK)
    ax.set_yticks(list(y), [SET_LABEL[s] for s in d.index])
    ax.set_xlim(0.5, 0.85)
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('Mean cross-validated AUC, logistic regression (0.5 = chance)')
    ax.set_title('Personality alone beats chance but is far weaker than academic data')
    fig.savefig(out / 'fig2_personality_alone.png')
    plt.close(fig)


def fig_power(res, out):
    p = pd.read_csv(res / 'followup' / 'power_summary.csv')
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for col, color, label in [('lr_detection_rate', BLUE, 'Likelihood-ratio test (in-sample)'),
                              ('cv_detection_rate', ORANGE, 'CV AUC gain test (out-of-sample)')]:
        ax.fill_between(p.multiplier, p[col + '_ci95_low'], p[col + '_ci95_high'],
                        color=color, alpha=0.15, lw=0)
        ax.plot(p.multiplier, p[col], '-o', color=color, lw=2, ms=6, mec='white', mew=1.5,
                label=label)
    ax.axhline(0.05, color=INK2, lw=1, ls='--')
    ax.text(p.multiplier.max(), 0.07, '5% false-positive level', ha='right', color=INK2,
            fontsize=9)
    ax.axvline(1, color=INK2, lw=1)
    ax.text(1.04, 0.86, 'Effect size\nwe estimated', color=INK2, fontsize=9, va='center')
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel('Simulated Big Five effect (multiple of the estimated effect)')
    ax.set_ylabel('Share of simulations detected')
    ax.set_title('At the estimated effect size, the CV AUC test usually misses it')
    ax.legend(loc='center right', bbox_to_anchor=(1, 0.33))
    fig.savefig(out / 'fig3_power_curve.png')
    plt.close(fig)


def fig_cutoffs(res, out):
    d = pd.read_csv(res / 'robustness' / 'repeated_cv_deltas.csv')
    meta = json.loads((res / 'robustness' / 'robustness_metadata.json').read_text())
    d = d[(d.metric == 'auc') & d.contrast.str.startswith('C_plus') & (d.model != 'SVM_RBF')]
    names = {'ge_300000_primary': '≥ ₹300k (median, primary)',
             'not_bottom25_ge_180000': 'Not bottom 25% (≥ ₹180k)',
             'top25_ge_370000': 'Top 25% (≥ ₹370k)', 'top10_ge_480000': 'Top 10% (≥ ₹480k)'}
    order = [k for k in meta['cutoffs_inr'] if k in names]
    rows = []
    for series, m in enumerate(['LogisticRegression', 'RandomForest']):
        for y, k in enumerate(order):
            r = d[(d.outcome == k) & (d.model == m)].iloc[0]
            rows.append({'series': series, 'y': len(order) - 1 - y, 'delta': r.delta,
                         'lo': r.ci95_low, 'hi': r.ci95_high})
    rows = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    zero_line(ax)
    interval_rows(ax, rows, [BLUE, ORANGE], [MODEL_LABEL['LogisticRegression'],
                                             MODEL_LABEL['RandomForest']], [0.12, -0.12])
    ax.set_yticks(range(len(order))[::-1], [names[k] for k in order])
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('Change in AUC, C + Big Five vs C (95% corrected CI)')
    ax.set_title('No salary cutoff shows a clear personality gain')
    ax.legend(loc='lower left', bbox_to_anchor=(0, -0.42), ncol=2)
    fig.savefig(out / 'fig4_cutoff_sensitivity.png')
    plt.close(fig)


def fig_traits(res, out):
    d = pd.read_csv(res / 'robustness' / 'bigfive_log_salary_coefs.csv')
    d = d.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    zero_line(ax)
    ax.hlines(d.index, d.pct_ci95_low, d.pct_ci95_high, color=BLUE, lw=2, zorder=2)
    ax.plot(d.pct_salary_change_per_sd, d.index, 'o', ms=7, color=BLUE, mec='white', mew=1.5,
            zorder=3)
    ax.set_yticks(d.index, [TRAIT_LABEL[t] for t in d.trait])
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('% change in annual salary per 1 SD of trait, controlling for set C (95% CI, HC3)')
    ax.set_title('Each trait shifts salary by about 3% or less per SD')
    fig.savefig(out / 'fig5_trait_salary_effects.png')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', default='results')
    parser.add_argument('--out', default='results/figures')
    args = parser.parse_args()
    res, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in [fig_auc_deltas, fig_personality_alone, fig_power, fig_cutoffs, fig_traits]:
        f(res, out)
    print(f'Saved figures to {out}')


if __name__ == '__main__':
    main()
