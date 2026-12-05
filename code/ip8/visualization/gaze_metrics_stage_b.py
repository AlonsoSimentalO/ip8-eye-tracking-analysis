"""Coverage, feature distributions, associations and held-out errors."""

import numpy as np
import pandas as pd

from ip8.visualization.phase4 import setup


LABELS = {'median_pupil_mm': 'Pupil Diameter (mm)',
          'median_amplitude_deg': 'Centroid Saccade Amplitude (°)',
          'mean_k': 'K coefficient (exploratory)'}
FLAGS = {'median_pupil_mm': 'pupil_eligible', 'median_amplitude_deg': 'amplitude_eligible',
         'mean_k': 'temporal_eligible'}
OUTCOMES = {'turn_recall': 'Immediate recall', 'jrd_mean_deg': 'JRD angular error',
            'recognition_pp': 'Scene recognition accuracy'}
POLICIES = [('Strict', '#2d6086'), ('Flexible', '#a95231')]


def forest(axes, values, terms, title, label, point, lower, upper):
    for j, (policy, color) in enumerate(POLICIES):
        rows = values[values.policy.eq(policy)].set_index('term').reindex(terms)
        x = rows[point].to_numpy(float)
        axes.errorbar(x, np.arange(len(terms)) + (j - .5) * .28, fmt='o', color=color,
                      xerr=[x - rows[lower].to_numpy(float), rows[upper].to_numpy(float) - x],
                      capsize=3, label=policy)
    axes.axvline(0, lw=.8, color='.45')
    axes.set(yticks=range(len(terms)), yticklabels=terms, title=title, xlabel=label)
    axes.invert_yaxis()
    axes.legend(fontsize=8)


def profiles(ax, data, field, grouping, color, label):
    for value, rows in data.groupby(grouping):
        people = rows.groupby(['person_alias', 'bin'])[field].mean()
        trajectory = people.groupby('bin').mean()
        ax.plot(trajectory.index, trajectory, marker='.', color=color.get(value), label=label.get(value, value))
    ax.set_xticks(range(1, 11))
    ax.set_xlabel('Relative time bin')
    ax.legend(fontsize=8)


def draw(out, data, tables, ibins, rbins, kbins):
    plt, save = setup(out)
    effects = tables['effects']
    primary = effects[effects.specification.eq('primary')]
    performance = primary[primary.domain.eq('performance')]
    context = primary[primary.domain.eq('context')]
    prediction = tables['prediction_summary'].query('cohort == "policy_eligible"')
    for study, frame in data.items():
        metrics = list(context.loc[context.study.eq(study), 'feature'].unique())
        endpoints = list(performance.loc[performance.study.eq(study), 'endpoint'].unique())
        for feature in metrics:
            label, flag = LABELS[feature], FLAGS[feature]
            eligible = frame[frame[flag]]
            fig, axes = plt.subplots(2, 2, figsize=(11, 7.4))
            group = 'age_group' if study == 'ismini' else 'condition'
            xticks = sorted(frame[group].unique())
            for j, (policy, color) in enumerate(POLICIES):
                selected = eligible[eligible.policy.eq(policy)]
                by_age = selected.groupby(group)[feature]
                raw = frame[frame.policy.eq(policy)].groupby(group).size().reindex(xticks)
                axes[0, 0].bar(np.arange(len(xticks)) + (j-.5)*.32, by_age.size().reindex(xticks) / raw,
                               width=.32, label=policy, color=color)
                positions = np.arange(len(xticks)) + (j-.5)*.32
                box = axes[0, 1].boxplot([by_age.get_group(x).to_numpy() for x in xticks],
                                        positions=positions, widths=.26, patch_artist=True, manage_ticks=False)
                for patch in box['boxes']:
                    patch.set(facecolor=color, alpha=.55)
                if study == 'rebecca':
                    person = selected.groupby(['person_alias', 'age_years'])[feature].mean().reset_index()
                    axes[1, 0].scatter(person.age_years, person[feature], s=10, alpha=.48, label=policy, color=color)
                else:
                    for level, rows in selected.groupby('condition'):
                        if level == 'A':
                            continue
                        axes[1, 0].scatter(rows.frame_brightness_weighted_mean, rows[feature],
                                           s=10, alpha=.33, color=color, label=f'{policy} {level}')
                    rows = selected[selected.condition.eq('A')]
                    axes[1, 0].scatter(rows.frame_brightness_weighted_mean, rows[feature],
                                       s=10, alpha=.33, color=color, label=f'{policy} A')
            axes[0, 0].set(xticks=range(len(xticks)), xticklabels=xticks, ylabel='Eligible episode fraction', ylim=(0, 1))
            axes[0, 0].legend()
            axes[0, 1].set(xticks=range(len(xticks)), xticklabels=xticks, ylabel=label)
            axes[1, 0].set(xlabel='Age (years)' if study == 'rebecca' else 'Nominal frame brightness (0–1)', ylabel=label)
            modeled = context[context.study.eq(study) & context.feature.eq(feature)]
            forest(axes[1, 1], modeled, list(modeled.term.unique()), 'Adjusted contrasts', label,
                   'effect', 'lower_95', 'upper_95')
            fig.suptitle(f'{study.title()} | {label}')
            save(fig, f'{study}_{feature}_coverage_and_context')

        for endpoint in endpoints:
            selected = performance[performance.study.eq(study) & performance.endpoint.eq(endpoint)].copy()
            fig, axes = plt.subplots(1, 2, figsize=(12, 3.9))
            names = [LABELS[feature] for feature in metrics]
            inc = selected.drop_duplicates('feature').set_index('feature').step
            association_names = [f'{LABELS[feature]} (+{inc[feature]:g})' for feature in metrics]
            selected['term'] = selected.feature.map(dict(zip(metrics, association_names)))
            forest(axes[0], selected, association_names, 'Adjusted association', selected.unit.iloc[0],
                   'effect', 'lower_95', 'upper_95')
            gain = prediction[prediction.study.eq(study) & prediction.endpoint.eq(endpoint)].assign(
                term=lambda x: x.feature.map(LABELS))
            forest(axes[1], gain, names, 'Participant-held-out prediction', f'MAE reduction ({selected.unit.iloc[0]})',
                   'mae_gain', 'lower_95', 'upper_95')
            fig.suptitle(f'{study.title()} | {OUTCOMES[endpoint]}')
            save(fig, f'{study}_{endpoint}_associations_and_prediction')

            diag = tables['residuals'].query('study == @study and endpoint == @endpoint and model == "with_gaze"')
            fig, axes = plt.subplots(2, len(metrics), figsize=(4.5 * len(metrics), 5.7), squeeze=False)
            for i, (policy, color) in enumerate(POLICIES):
                for j, feature in enumerate(metrics):
                    rows = diag[diag.policy.eq(policy) & diag.feature.eq(feature)]
                    ax = axes[i, j]
                    ax.scatter(rows.fitted, rows.residual, s=10, alpha=.55, color=color)
                    ax.axhline(0, lw=.8, color='.45')
                    ax.set(title=f'{policy} | {LABELS[feature]}', xlabel='Fitted outcome', ylabel='Observed minus fitted')
            save(fig, f'{study}_{endpoint}_residual_diagnostics')

            variations = effects[effects.study.eq(study) & effects.endpoint.eq(endpoint) & effects.term.eq('gaze')
                                 & ~effects.specification.str.endswith('_matched_original')]
            fig, axes = plt.subplots(1, len(metrics), figsize=(5.2 * len(metrics), 6), squeeze=False)
            for ax, feature in zip(axes[0], metrics):
                rows = variations[variations.feature.eq(feature)].assign(term=lambda x: x.specification)
                rows = rows[rows.unit.eq(selected.unit.iloc[0])]
                forest(ax, rows, list(rows.term.unique()), LABELS[feature], selected.unit.iloc[0],
                       'effect', 'lower_95', 'upper_95')
            save(fig, f'{study}_{endpoint}_sensitivity')

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.7))
    for row, (study, bins) in enumerate([('ismini', ibins), ('rebecca', rbins)]):
        frame = data[study]
        group = 'age_group' if study == 'ismini' else 'condition'
        selected = bins.merge(frame.loc[frame.pupil_eligible, ['media_interval_id', 'policy']],
                              on=['media_interval_id', 'policy'], validate='many_to_one')
        for ax, (policy, _) in zip(axes[row], POLICIES):
            color = dict(Older='#a95231', Younger='#2d6086', A='#2d6086', B='#a95231')
            profiles(ax, selected[selected.policy.eq(policy) & selected.eligible_bin_support],
                     'median_pupil_mm', group, color, {})
            ax.set(title=f'{study.title()} | {policy}', ylabel='Pupil Diameter (mm)')
    fig.suptitle('Participant-weighted learning profiles')
    save(fig, 'pupil_temporal_profiles')

    cols = ['media_interval_id', 'policy', 'person_alias', 'condition']
    rb = kbins.merge(data['rebecca'].loc[data['rebecca'].temporal_eligible, cols],
                     left_on=['episode', 'policy'], right_on=['media_interval_id', 'policy'], validate='many_to_one')
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5))
    for i, (policy, _) in enumerate(POLICIES):
        for j, (field, label) in enumerate([('k_fixed', 'K coefficient (exploratory)'),
                                            ('k_within_episode', 'Route-centered K'),
                                            ('mean_amplitude_deg', 'Mean angle (°)'),
                                            ('mean_fixation_ms', 'Mean preceding fixation (ms)')]):
            profiles(axes[i, j], rb[rb.policy.eq(policy)], field, 'condition', {'A': '#2d6086', 'B': '#a95231'}, {})
            axes[i, j].set(title=policy, ylabel=label)
    fig.suptitle('Rebecca | Participant-weighted K and component profiles')
    save(fig, 'rebecca_k_and_component_temporal_profiles')

    secondary = effects[effects.domain.eq('performance') & effects.specification.eq('secondary')].copy()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (endpoint, title) in zip(axes, [('hit_rate_pp', 'Original-scene hits'),
                                           ('correct_rejection_pp', 'Foil correct rejection'),
                                           ('log_rt', 'Answered original response time')]):
        rows = secondary[secondary.endpoint.eq(endpoint)].copy()
        increments = rows.drop_duplicates('feature').set_index('feature').step
        names = {feature: f'{label} (+{increments[feature]:g})' for feature, label in LABELS.items()}
        rows['term'] = rows.feature.map(names)
        if endpoint == 'log_rt':
            for field in ['effect', 'lower_95', 'upper_95']:
                rows[field] = 100 * np.expm1(rows[field])
        forest(ax, rows, list(names.values()), title,
               'Change in geometric mean RT (%)' if endpoint == 'log_rt' else 'Percentage points',
               'effect', 'lower_95', 'upper_95')
    fig.suptitle('Rebecca | Secondary recognition endpoints (pointwise 95% intervals)')
    save(fig, 'rebecca_secondary_recognition_associations')
