"""RQ2 score support and model-derived contrasts; no hidden extrapolation or tests."""
import numpy as np
import pandas as pd
from ip8.visualization.phase4 import setup, COLORS
from ip8.visualization.rq1_examples import NAMES


def figures(out, cfg, tables, results, all_people):
    feature_list = [f for fs in cfg['features'].values() for f in fs]
    primary_radius = cfg['primary_support_radius_points']
    for version in cfg['versions']:
        folder = out/version; folder.mkdir()
        plt, save = setup(folder)
        fig, axes = plt.subplots(3, 2, figsize=(12, 12))
        for row, family in enumerate(cfg['sources']):
            people = results[(family, version)]['people']
            for ax, variable in zip(axes[row], ['MRT40', 'VSM24']):
                for age in ['Younger', 'Older']:
                    values = np.sort(people.loc[people.age_group == age, variable].to_numpy())
                    ax.step(values, np.arange(1, len(values)+1)/len(values), where='post', color=COLORS[age], label=f'{age}: {len(values)} people')
                    ax.plot(values, np.full(len(values), -.04 if age == 'Younger' else -.08), '|', color=COLORS[age])
                ax.set(title=family+' cohort', xlabel=variable, ylabel='Cumulative participant fraction', ylim=(-.12, 1.04))
                ax.legend(fontsize=8)
        fig.suptitle(version+': actual eligible people, one score observation per person')
        save(fig, '01_score_distributions')
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharex=True, sharey=True)
        anchors = {r['family']: r for r in tables['anchor_choices']}
        for ax, family in zip(axes, cfg['sources']):
            people = results[(family, version)]['people']
            for age, marker in [('Younger', 'o'), ('Older', '^')]:
                p = people[people.age_group == age]
                ax.scatter(p.MRT40, p.VSM24, color=COLORS[age], marker=marker, alpha=.65, s=35, label=age)
            supported = [r for r in results[(family, version)]['primary_rows'] if r['supported']]
            if supported:
                ax.scatter([r['MRT40'] for r in supported], [r['VSM24'] for r in supported], marker='s', s=130,
                           facecolors='none', edgecolors='black', label='Local support screen')
            anchor = anchors[family]
            if anchor['MRT40'] is not None:
                ax.scatter(anchor['MRT40'], anchor['VSM24'], marker='*', s=180, c='gold', edgecolors='black', label='Fixed Strict anchor')
            ax.set(title=family, xlabel='MRT40', ylabel='VSM24')
            ax.legend(fontsize=7)
        fig.suptitle(version+': joint score support; identical points can overlap, no jitter or matching')
        save(fig, '02_joint_support')
        curves = pd.DataFrame(tables['conditional_contrasts'])
        profiles = pd.DataFrame(tables['score_curve_support'])
        if len(curves):
            fig, axes = plt.subplots(4, 2, figsize=(13, 16))
            for row, feature in enumerate(feature_list):
                for ax, focal, model in zip(axes[row], ['MRT40', 'VSM24'], ['M4_age_MRT', 'M5_age_VSM']):
                    d = curves[(curves.version == version) & (curves.feature == feature) & (curves.model == model)].sort_values(focal)
                    grid = profiles[(profiles.version == version) & (profiles.feature == feature) & (profiles.model == model)].sort_values(focal)
                    indexed = d.set_index(focal)
                    y = [indexed.loc[x, 'estimate'] if x in indexed.index else np.nan for x in grid[focal]]
                    lo = [indexed.loc[x, 'lower_95'] if x in indexed.index else np.nan for x in grid[focal]]
                    hi = [indexed.loc[x, 'upper_95'] if x in indexed.index else np.nan for x in grid[focal]]
                    ax.plot(grid[focal], y, '-o', ms=4, color='#3978a8')
                    ax.fill_between(grid[focal], lo, hi, alpha=.18, color='#3978a8')
                    if len(d):
                        ax.errorbar(d[focal].to_numpy(), d.estimate.to_numpy(),
                                    yerr=[(d.estimate-d.lower_95).to_numpy(), (d.upper_95-d.estimate).to_numpy()],
                                    fmt='none', ecolor='#3978a8', capsize=3, lw=1)
                    ax.axhline(0, c='gray', lw=.8)
                    other = 'VSM24' if focal == 'MRT40' else 'MRT40'
                    value = grid[other].iloc[0] if len(grid) else None
                    ax.set(xlabel=focal, ylabel='Older minus Younger', title=NAMES[feature]+f'\n{other} held at {value:g}' if value is not None else NAMES[feature])
                    if not len(d): ax.text(.5, .5, 'No local support', transform=ax.transAxes, ha='center')
            fig.suptitle(version+': original M4/M5 contrasts; pointwise 95% intervals, gaps unsupported')
            save(fig, '03_age_ability_contrasts')
        audit = pd.DataFrame(tables['support_audit'])
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        contexts = ['primary', 'A', 'M', 'R']
        for ax, family in zip(axes, cfg['sources']):
            d = audit[(audit.version == version) & (audit.family == family) & (audit.radius_points == primary_radius)].set_index('context')
            values = [d.loc[c, 'supported_observed_profiles'] for c in contexts]
            ax.bar(range(4), values, color='#3978a8')
            ax.set_xticks(range(4), ['Pooled', 'Abstract', 'Mixed', 'Realistic'], rotation=20)
            ax.set(title=family, ylabel='Supported observed score pairs')
        fig.suptitle(version+': context-specific support; profile counts are not independent people')
        save(fig, '04_context_support')
        sensitivity = pd.DataFrame(tables['sensitivity_age_contrasts'])
        fig, axes = plt.subplots(2, 2, figsize=(13, 8))
        for ax, feature in zip(axes.flat, feature_list):
            rows = sensitivity[(sensitivity.version == version) & (sensitivity.feature == feature)]
            for i, r in enumerate(rows.to_dict('records')):
                ax.errorbar(r['estimate'], i, xerr=[[r['estimate']-r['lower_95']], [r['upper_95']-r['estimate']]],
                            fmt='o', c='#3978a8' if r['supported'] else '#aaa', capsize=3)
            ax.set_yticks(range(len(rows)), rows.context)
            ax.axvline(0, c='gray', lw=.8)
            ax.set(title=NAMES[feature], xlabel='Older minus Younger; 95% interval')
        fig.suptitle(version+': reused constant-age sensitivities; gray = anchor not locally supported')
        save(fig, '05_subset_sensitivities')
    folder = out/'Comparison'; folder.mkdir()
    plt, save = setup(folder)
    audit = pd.DataFrame(tables['support_audit'])
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, family in zip(axes, cfg['sources']):
        for version, color in [('Strict', '#3978a8'), ('Flexible', '#c16c36')]:
            d = audit[(audit.version == version) & (audit.family == family) & (audit.context == 'primary')].sort_values('radius_points')
            ax.plot(d.radius_points, d.supported_observed_profiles, '-o', color=color, label=version)
        ax.set(title=family, xlabel='Neighborhood radius in each score (points)', ylabel='Supported observed profiles', xticks=[1, 2, 4])
        ax.legend()
    fig.suptitle('Support sensitivity fixed from scores only; wider proximity does not prove comparability')
    save(fig, '01_support_sensitivity')
    curves = pd.DataFrame(tables['conditional_contrasts'])
    if len(curves):
        fig, axes = plt.subplots(4, 2, figsize=(13, 16))
        for row, feature in enumerate(feature_list):
            for ax, focal in zip(axes[row], ['MRT40', 'VSM24']):
                for version, color in [('Strict', '#3978a8'), ('Flexible', '#c16c36')]:
                    d = curves[(curves.version == version) & (curves.feature == feature) & (curves.focal == focal)].sort_values(focal)
                    for r in d.to_dict('records'):
                        ax.errorbar(r[focal]+(-.08 if version == 'Strict' else .08), r['estimate'],
                                    yerr=[[r['estimate']-r['lower_95']], [r['upper_95']-r['estimate']]],
                                    fmt='o', c=color, capsize=2, label=version if r == d.to_dict('records')[0] else None)
                ax.axhline(0, c='gray', lw=.8); ax.set(title=NAMES[feature], xlabel=focal, ylabel='Older minus Younger')
                ax.legend(fontsize=7)
        fig.suptitle('Same Strict score anchor across policies; only locally supported evaluations shown')
        save(fig, '02_contrast_comparison')
    m6 = pd.DataFrame(tables['rendering_age_contrasts'])
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, feature in zip(axes.flat, feature_list):
        for version, color, offset in [('Strict', '#3978a8', -.12), ('Flexible', '#c16c36', .12)]:
            d = m6[(m6.feature == feature) & (m6.version == version)]
            for i, style in enumerate(['A', 'M', 'R']):
                r = d[d.condition == style].iloc[0]
                if r.supported:
                    ax.errorbar(r.estimate, i+offset, xerr=[[r.estimate-r.lower_95], [r.upper_95-r.estimate]], fmt='o', c=color, capsize=3)
                else:
                    ax.text(.02, i+offset, version+': anchor unsupported', transform=ax.get_yaxis_transform(),
                            va='center', fontsize=8, color=color)
        ax.set_yticks(range(3), ['Abstract', 'Mixed', 'Realistic']); ax.set_ylim(2.5, -.5)
        available = m6[(m6.feature == feature) & m6.supported]
        if len(available):
            ax.axvline(0, c='gray', lw=.8)
            ax.set_xlabel('Reused M6 age contrast; pointwise 95% interval')
        else:
            ax.set_xticks([])
            ax.set_xlabel('No locally supported age estimate at the fixed anchor')
        ax.set_title(NAMES[feature])
    fig.suptitle('Rendering-specific inference withheld when anchor lacks local two-age support')
    save(fig, '03_rendering_support')
