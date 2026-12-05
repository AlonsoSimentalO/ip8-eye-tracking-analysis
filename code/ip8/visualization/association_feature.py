"""Reusable one-endpoint association figures with explicit units and sensitivities."""
import numpy as np
from scipy import stats
from ip8.visualization.phase4 import setup, COLORS
from ip8.visualization.phase5 import forest
from ip8.visualization.temporal_phase5 import collections_person_style


TERMS = ['Older', 'Mixed', 'Realistic', 'MRT_z', 'VSM_z', 'Support_between_10pp', 'Support_within_10pp']
INTERACTIONS = ['Older_x_MRT', 'Older_x_VSM', 'Older_x_Mixed', 'Older_x_Realistic']
TARGETS = ['Older', 'MRT_z', 'VSM_z']


def panel(ax, coefficients, models, terms, title, unit):
    palette = ['#3978a8', '#679b69', '#c16c36', '#955a86']
    for i, model in enumerate(models):
        offset = (i-(len(models)-1)/2)*.2
        forest(ax, [r for r in coefficients if r['model'] == model], terms, title, palette[i], offset, model)
    ax.set_ylim(len(terms)-.4, -.6)
    ax.set_xlabel('Estimate and pointwise 95% interval; '+unit)
    ax.legend(fontsize=7)


def figures(folder, version, result, bin_rows, cfg):
    tables, summary, fitted = result
    feature, label = cfg['plot_feature'], cfg['plot_feature_label']
    plt, save = setup(folder)
    data = fitted[('M3_quality', feature)][5]
    fig, ax = plt.subplots(figsize=(10, 4))
    coverage = [r for r in tables['model_coverage'] if r['model'] == 'M3_quality']
    ax.bar(range(6), [r['episodes'] for r in coverage], color=[COLORS[r['age_group']] for r in coverage])
    ax.set_xticks(range(6), [r['age_group']+'\n'+r['condition'] for r in coverage])
    for i, r in enumerate(coverage):
        ax.text(i, r['episodes']+.6, f"{r['episodes']} ep / {r['participants']} p", ha='center', fontsize=8)
    ax.set(ylabel='Eligible episodes', ylim=(0, max(r['episodes'] for r in coverage)*1.18),
           title=version+': model support; all 483 episodes retained')
    save(fig, '01_coverage')
    groups = [(a, c) for a in ['Younger', 'Older'] for c in ['A', 'M', 'R']]
    values = [[r[feature] for r in data if r['age_group'] == a and r['condition'] == c] for a, c in groups]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.boxplot(values, tick_labels=[a+'\n'+c for a, c in groups], showfliers=False)
    for i, ((age, _), vals) in enumerate(zip(groups, values), 1):
        ax.scatter(np.linspace(i-.18, i+.18, len(vals)), sorted(vals), s=12, alpha=.6, color=COLORS[age])
    ax.set(ylabel=label, title=version+': every eligible episode; repeated observations')
    save(fig, '02_endpoint_distribution')
    fig, ax = plt.subplots(figsize=(10, 5))
    forest(ax, [r for r in tables['coefficients'] if r['model'] == 'M3_quality'], TERMS, version+': primary quality-adjusted associations')
    ax.set_xlabel('Estimate and pointwise 95% interval; '+label)
    save(fig, '03_primary_coefficients')
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, term in zip(axes, TARGETS):
        rows = [r for r in tables['coefficients'] if r['term'] == term and r['model'] in ['M1_design', 'M2_abilities', 'M3_quality']]
        for i, r in enumerate(rows):
            ax.errorbar(i, r['estimate'], yerr=[[r['estimate']-r['lower_95']], [r['upper_95']-r['estimate']]], fmt='o', capsize=3)
        ax.set_xticks(range(len(rows)), [r['model'].split('_')[0] for r in rows])
        ax.axhline(0, color='gray', lw=.8)
        ax.set(title=term, ylabel=label)
    fig.suptitle(version+': design / ability / quality conditioning')
    save(fig, '04_model_sequence')
    fig, ax = plt.subplots(figsize=(10, 4))
    forest(ax, [r for r in tables['coefficients'] if r['term'] in INTERACTIONS], INTERACTIONS, version+': separate exploratory interaction specifications')
    ax.set_xlabel('Estimate and pointwise 95% interval; '+label)
    save(fig, '05_interactions')
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    residuals = [r for r in tables['residuals'] if r['model'] == 'M3_quality']
    for age in ['Younger', 'Older']:
        g = [r for r in residuals if r['age_group'] == age]
        axes[0].scatter([r['conditional_fitted'] for r in g], [r['conditional_residual'] for r in g], s=12, alpha=.6, color=COLORS[age], label=age)
        axes[2].scatter([r['support_percent'] for r in g], [r['conditional_residual'] for r in g], s=12, alpha=.6, color=COLORS[age])
    theoretical, ordered = stats.probplot([r['standardized_residual'] for r in residuals], fit=False)
    axes[1].scatter(theoretical, ordered, s=10)
    axes[1].plot([-3, 3], [-3, 3], color='gray', lw=.8)
    axes[0].set(xlabel='Conditional fitted; '+label, ylabel='Conditional residual')
    axes[0].axhline(0, color='gray', lw=.8)
    axes[0].legend(fontsize=7)
    axes[1].set(xlabel='Normal theoretical quantile', ylabel='Standardized residual')
    axes[2].set(xlabel='Whole-episode support (%)', ylabel='Conditional residual')
    axes[2].axhline(0, color='gray', lw=.8)
    fig.suptitle(version+': in-sample residual diagnostics, not prediction validation')
    save(fig, '06_residual_diagnostics')
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, term in enumerate([*TARGETS, 'Realistic']):
        vals = sorted(r['change_in_full_SE'] for r in tables['primary_influence'] if r['term'] == term and r['change_in_full_SE'] is not None)
        ax.scatter(np.linspace(i-.2, i+.2, len(vals)), vals, s=12)
    ax.set_xticks(range(4), ['Older', 'MRT', 'VSM', 'Realistic'])
    ax.axhline(0, color='gray', lw=.8)
    ax.set(ylabel='Change / full model SE', title=version+': every participant deletion; variance components held fixed')
    save(fig, '07_influence')
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    panel(axes[0], tables['coefficients'], ['M3_quality', 'S_common_M3', cfg['plot_sensitivity_model']], TARGETS,
          cfg['plot_sensitivity_label'], label)
    panel(axes[1], tables['coefficients'], ['M3_quality', 'S_raw_M3'], TARGETS,
          'Raw input diagnostic on identical primary membership', label)
    fig.suptitle(version+': declared measurement sensitivities')
    save(fig, '08_sensitivities')
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True)
    eligible = {r['media_interval_id'] for r in data}
    bins = [r for r in bin_rows if r['version'] == version and r['media_interval_id'] in eligible]
    for ax, (age, style) in zip(axes.flat, groups):
        ids = {r['media_interval_id'] for r in bins if r['age_group'] == age and r['condition'] == style}
        for key in sorted(ids):
            local = sorted([r for r in bins if r['media_interval_id'] == key], key=lambda r: r['bin'])
            ax.plot([(r['bin']-.5)/10 for r in local], [r['mean_event_duration_ms'] if r['mean_event_duration_ms'] is not None else np.nan for r in local],
                    color=COLORS[age], lw=.6, alpha=.35)
        ax.set(title=age+' '+style, xlabel='Relative episode time', ylabel='Mean duration by event midpoint (ms)')
    fig.suptitle(version+': complete-event midpoint profiles; descriptive, no new temporal-change outcome')
    save(fig, '09_event_midpoint_profiles')
    people = {r['person_alias']: r for r in data}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, field in zip(axes, ['MRT40', 'VSM24']):
        for age in ['Younger', 'Older']:
            vals = [float(r[field]) for r in people.values() if r['age_group'] == age]
            ax.hist(vals, bins=10, alpha=.5, label=age, color=COLORS[age])
        ax.set(xlabel=field, ylabel='Unique eligible people')
        ax.legend()
    fig.suptitle(version+': ability composition, one observation/person')
    save(fig, '10_ability_composition')
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    aggregated = collections_person_style(data, feature)
    for i, ability in enumerate(['MRT40', 'VSM24']):
        for ax, style in zip(axes[i], ['A', 'M', 'R']):
            for age in ['Younger', 'Older']:
                rows = [r for r in aggregated if r['condition'] == style and r['age_group'] == age]
                ax.scatter([r[ability] for r in rows], [r[feature] for r in rows], s=16, color=COLORS[age], alpha=.7, label=age)
            ax.set(xlabel=ability, ylabel='Person/style '+label, title=style)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(version+': descriptive person/style relationships; no fitted trend')
    save(fig, '11_ability_relationships')
    fig, ax = plt.subplots(figsize=(10, 4))
    res = [r for r in tables['residual_by_age_style'] if r['model'] == 'M3_quality']
    ax.bar(range(len(res)), [r['residual_SD'] for r in res], color=[COLORS[r['age_group']] for r in res])
    ax.set_xticks(range(len(res)), [r['age_group']+'\n'+r['condition'] for r in res])
    ax.set(ylabel='Conditional residual SD; '+label, title=version+': residual variance by age and rendering')
    save(fig, '12_residual_groups')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, field in zip(axes, ['MRT40', 'VSM24']):
        for i, age in enumerate(['Younger', 'Older']):
            vals = sorted(float(r[field]) for r in people.values() if r['age_group'] == age)
            ax.scatter(vals, np.linspace(i-.2, i+.2, len(vals)), s=16, color=COLORS[age])
        ax.set_yticks([0, 1], ['Younger', 'Older'])
        ax.set(xlabel=field+' supplied score', title='One point per eligible participant')
    fig.suptitle(version+': ability overlap; no low/high split')
    save(fig, '13_ability_overlap')
    fig, ax = plt.subplots(figsize=(10, 4))
    panel(ax, tables['coefficients'], ['M3_quality', 'S_common_M3', 'S_no_realistic_M3'], TARGETS,
          version+': full, common-set and no-Realistic M3', label)
    save(fig, '14_subset_sensitivities')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for age in ['Younger', 'Older']:
        rows = [r for r in data if r['age_group'] == age]
        axes[0].scatter([r['complete_fixation_events'] for r in rows], [r[feature] for r in rows], s=12, alpha=.6, color=COLORS[age], label=age)
        axes[1].scatter([r['censored_fraction']*100 for r in rows], [r[feature] for r in rows], s=12, alpha=.6, color=COLORS[age])
    axes[0].set(xlabel='Complete fixation count', ylabel=label)
    axes[1].set(xlabel='Candidate events censored (%)', ylabel=label)
    axes[0].legend()
    fig.suptitle(version+': measurement composition, all primary-eligible episodes')
    save(fig, '15_event_quality')


def compare_figures(folder, results, cfg):
    plt, save = setup(folder)
    label = cfg['plot_feature_label']
    for model, name, title in [('M3_quality', '01_primary_comparison', 'Primary quality-adjusted association'),
                               ('S_common_M3', '02_common_set', 'Identical episode membership'),
                               (cfg['plot_sensitivity_model'], '03_censoring_sensitivity', cfg['plot_sensitivity_label'])]:
        fig, ax = plt.subplots(figsize=(11, 5))
        for version, color, offset in [('Strict', '#3978a8', -.12), ('Flexible', '#c16c36', .12)]:
            forest(ax, [r for r in results[version][0]['coefficients'] if r['model'] == model], TERMS, title, color, offset, version)
        ax.set_ylim(len(TERMS)-.4, -.6)
        ax.set_xlabel('Estimate and pointwise 95% interval; '+label)
        ax.legend()
        save(fig, name)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for ax, version in zip(axes, cfg['versions']):
        for source, color, offset in [('primary', '#3978a8', -.12), ('cluster_OLS', '#c16c36', .12)]:
            rows = [r for r in results[version][0]['coefficients'] if r['model'] == 'M3_quality'] if source == 'primary' else results[version][0]['primary_cluster_OLS']
            forest(ax, rows, TARGETS, version, color, offset, source)
        ax.set_ylim(2.6, -.6)
        ax.set_xlabel('Estimate and pointwise 95% interval; '+label)
        ax.legend(fontsize=7)
    fig.suptitle('Same-design estimator/covariance sensitivity')
    save(fig, '04_cluster_OLS_comparison')
    fig, ax = plt.subplots(figsize=(12, 4))
    for version, color, offset in [('Strict', '#3978a8', -.12), ('Flexible', '#c16c36', .12)]:
        forest(ax, [r for r in results[version][0]['coefficients'] if r['term'] in INTERACTIONS], INTERACTIONS,
               'Matched separate exploratory interaction specifications', color, offset, version)
    ax.set_ylim(3.6, -.6)
    ax.set_xlabel('Estimate and pointwise 95% interval; '+label)
    ax.legend()
    save(fig, '05_interactions_comparison')
