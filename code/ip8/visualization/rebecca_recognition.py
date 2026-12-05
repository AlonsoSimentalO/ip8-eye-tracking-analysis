"""Plot recognition and response-time associations in their original units."""

import numpy as np

from ip8.visualization.phase4 import setup
from ip8.visualization.rebecca_age import LABELS


def forest(ax, frame, features, color, label, offset=0):
    result = frame.set_index('feature').loc[features]
    se = [result.effect - result.lower_95, result.upper_95 - result.effect]
    ax.errorbar(result.effect, np.arange(len(features)) + offset, xerr=se, fmt='o', color=color,
                capsize=3, label=label)


def figures(out, tables, data):
    plt, save = setup(out)
    effects = tables['effects']
    gaze = effects.query('term == "gaze"')
    features = list(gaze.feature.unique())
    steps = gaze.drop_duplicates('feature').set_index('feature').increment
    titles = [f'{LABELS[f].split(" (")[0]} (+{steps[f]:g}{" ms" if f.endswith("_ms") else ""})'
              for f in features]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
    for ax, policy in zip(axes, ('Strict', 'Flexible')):
        sample = gaze.query('endpoint == "accuracy" and denominator == "scheduled" and policy == @policy')
        for model, offset, color, line in [('without_age', -.11, '#647583', 'Without age'),
                                           ('with_age', .11, '#28658a', 'With age')]:
            forest(ax, sample[sample.model.eq(model)], features, color, line, offset)
        ax.axvline(0, color='#bbbbbb', lw=1)
        ax.set(title=policy, xlabel='Difference in recognition accuracy (pp)',
               yticks=range(len(features)), yticklabels=titles)
    axes[0].invert_yaxis()
    axes[-1].legend(loc='best')
    fig.suptitle('Rebecca | Scene recognition and learning gaze')
    save(fig, '01_recognition_accuracy_age_adjustment')

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    endpoints = [('hit_rate', 'Original-scene hit rate', 'Difference (pp)'),
                 ('correct_rejection', 'Foil correct-rejection rate', 'Difference (pp)'),
                 ('rt_originals', 'Response time on originals', 'Geometric mean difference (%)')]
    for ax, (endpoint, title, unit) in zip(axes, endpoints):
        sample = gaze.query('policy == "Strict" and endpoint == @endpoint and model == "with_age" '
                            'and denominator != "hits_only"')
        forest(ax, sample, features, '#28658a', 'With age')
        ax.axvline(0, color='#bbbbbb', lw=1)
        ax.set(title=title, xlabel=unit, yticks=range(len(features)), yticklabels=titles)
    axes[0].invert_yaxis()
    fig.suptitle('Rebecca | Secondary recognition outcomes with continuous age')
    save(fig, '02_secondary_recognition_outcomes')

    fig, ax = plt.subplots(figsize=(8, 4.6))
    observed = data.query('policy == "Strict" and eligible').groupby(['study_alias', 'age_years']).correct.mean()
    ax.scatter(observed.index.get_level_values('age_years'), 100 * observed, s=25, alpha=.55,
               color='#647583', label='Participant accuracy (unadjusted)')
    for model, color, style, line in [('quadratic_age', '#ad5e35', '--', 'Adjusted quadratic'),
                                       ('with_age', '#28658a', '-', 'Adjusted linear')]:
        curve = tables['age_curve'].query('model == @model')
        ax.plot(curve.age_years, curve.effect, color=color, ls=style, label=line)
        ax.fill_between(curve.age_years, curve.lower_95, curve.upper_95, color=color, alpha=.14)
    ax.set(title='Rebecca | Age and scene recognition (Strict)', xlabel='Age (years)', ylabel='Accuracy (%)')
    ax.legend(fontsize=9)
    save(fig, '03_continuous_age_and_accuracy')
