"""Continuous-age trends and age-adjusted JRD comparisons."""

import numpy as np

from ip8.visualization.phase4 import setup


LABELS = {
    'rms_spatial_dispersion': 'Global RMS (normalized)',
    'normalized_grid_entropy': 'Grid entropy (normalized)',
    'temporal_rms_change': 'Temporal RMS change (normalized)',
    'mean_fixation_duration_ms': 'Mean fixation duration (ms)',
    'jrd_mean_deg': 'JRD angular error (degrees)',
}


def figures(out, tables, participant_means, people):
    plt, save = setup(out)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharex=True)
    for (outcome, observed), ax in zip(participant_means, axes.flat):
        ax.scatter(observed.age_years, observed['mean'], color='#647583', alpha=.55, s=18,
                   label='Participant mean (unadjusted)')
        for model, color, style, label in [('quadratic_age', '#ad5e35', '--', 'Adjusted quadratic'),
                                           ('linear_age', '#28658a', '-', 'Adjusted linear')]:
            curve = tables['age_curves'].query('outcome == @outcome and model == @model')
            ax.plot(curve.age_years, curve.estimate, color=color, ls=style, label=label)
            ax.fill_between(curve.age_years, curve.lower_95, curve.upper_95, color=color, alpha=.14)
        ax.set(title=f'{LABELS[outcome]} | {len(observed)} people', xlabel='Age (years)')
    axes[0, 0].legend(fontsize=8)
    ax = axes[1, 2]
    ages = np.arange(people.age_years.min(), people.age_years.max() + 1)
    ax.bar(ages, people.age_years.value_counts().reindex(ages, fill_value=0), color='#647583')
    ax.set(title='Behavioral cohort | 60 people', ylabel='People', xlabel='Age (years)')
    ax.set_xticks([19, 22, 25, 28, 31, 33])
    for ax in axes.flat:
        ax.tick_params(labelbottom=True)
    fig.suptitle('Rebecca | Strict route-level age patterns and pointwise 95% intervals')
    save(fig, '01_continuous_age_patterns')

    comparisons = tables['jrd_comparisons']
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharex=True, sharey=True)
    for ax, (cohort, sample) in zip(axes, comparisons.groupby('cohort', sort=False)):
        y = np.arange(len(sample))
        for method, offset, color, name in [('original', -.11, '#647583', 'Original'),
                                             ('adjusted', .11, '#28658a', 'With age')]:
            center = sample[f'{method}_estimate']
            ci = [center - sample[f'{method}_lower_95'], sample[f'{method}_upper_95'] - center]
            ax.errorbar(center, y + offset, xerr=ci, fmt='o', color=color, capsize=3, label=name)
        titles = [f'{LABELS[f].split(" (")[0]} (+{s:g}{" ms" if f.endswith("_ms") else ""})'
                  for f, s in zip(sample.feature, sample.step)]
        ax.set(title=cohort, yticks=y, yticklabels=titles, xlabel='Difference in JRD error (degrees)')
        ax.axvline(0, color='#bbbbbb', lw=1)
    axes[0].invert_yaxis()
    axes[-1].legend(loc='best')
    save(fig, '02_jrd_age_adjustment')
