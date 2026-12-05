"""Matched policy figures for the bounded immediate-recall branch."""
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from scipy import stats
from ip8.visualization.phase4 import setup, COLORS


LABELS = {'rms_spatial_dispersion': 'Global RMS (normalized x/y)',
          'normalized_grid_entropy': 'Grid entropy (0-1)'}


def interval(ax, data, x, color, label=None, offset=0):
    if not len(data): return
    y = data.estimate.to_numpy(float)
    ax.errorbar(np.asarray(x)+offset, y,
        yerr=np.array([y-data.lower_95, data.upper_95-y]), fmt='o', markersize=4,
        capsize=3, color=color, label=label, lw=1)


def figures(out, registries, supports, tables, cfg):
    features = cfg['features']; stimuli = cfg['stimuli']
    limits = {}
    for f in features:
        all_rows = pd.concat([pd.DataFrame(tables[v]['age_contrasts']).query('model == "N_quality" and supported')
            for v in cfg['versions']])
        selected = all_rows[all_rows.feature == f]
        extent = max(abs(selected.lower_95.min()), abs(selected.upper_95.max()))*1.12
        limits[f] = (-extent, extent)
    for version in cfg['versions']:
        plt, save = setup(out/version)
        r = registries[version]; selected = r[r.eligible]; t = {k: pd.DataFrame(v) for k, v in tables[version].items()}
        support = supports[version].query('scope == "Eligible"')
        fig, axes = plt.subplots(2, 3, figsize=(13, 6))
        vmax = max(support.Younger.max(), support.Older.max())
        for ax, s in zip(axes.flat, stimuli):
            cell = support[support.stimulus == s]
            matrix = cell[['Younger', 'Older']].to_numpy().T
            im = ax.imshow(matrix, vmin=0, vmax=vmax, cmap='Blues', aspect='auto')
            for i in range(2):
                for j in range(8):
                    ax.text(j, i, str(matrix[i, j]), ha='center', va='center',
                        color='white' if matrix[i, j] > .55*vmax else 'black', fontsize=9)
            for j, ok in enumerate(cell.supported):
                if ok: ax.add_patch(Rectangle((j-.49, -.49), .98, 1.98, fill=False, ec='#c16c36', lw=2))
            ax.set(title=s, xlabel='Supplied immediate recall (0-7)', yticks=[0, 1], yticklabels=['Younger', 'Older'], xticks=range(8))
        fig.suptitle(version+': unique people per exact score/stimulus; outline >=3 per age is only minimal redundancy')
        save(fig, '01_exact_score_support')
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for j, age in enumerate(COLORS):
            counts = [len(selected[(selected.age_group == age) & (selected.stimulus == s)]) for s in stimuli]
            axes[0].bar(np.arange(6)+(j-.5)*.35, counts, .35, color=COLORS[age], label=age)
        axes[0].set(xticks=range(6), xticklabels=stimuli, ylabel='Eligible episodes / people within cell', ylim=(0, 44))
        axes[0].legend()
        for age in COLORS:
            group = r[r.age_group == age]
            for ok, marker in [(False, 'x'), (True, 'o')]:
                cell = group[group.eligible == ok]
                axes[1].scatter(cell.turn_recall+np.linspace(-.12, .12, len(cell)), cell.overall_support_percent,
                    s=12, alpha=.45, marker=marker, color=COLORS[age], label=age+(' eligible' if ok else ' retained unsupported'))
        axes[1].set(xlabel='Supplied immediate recall', ylabel='Supported episode time (%)', xticks=range(8), ylim=(0, 103))
        axes[1].legend(fontsize=7)
        fig.suptitle(version+': quality selection is retained explicitly; repeated episodes are not independent people')
        save(fig, '02_coverage_and_quality')
        fig, axes = plt.subplots(2, 6, figsize=(17, 6))
        for i, f in enumerate(features):
            for ax, s in zip(axes[i], stimuli):
                for age in COLORS:
                    cell = selected[(selected.stimulus == s) & (selected.age_group == age)]
                    ax.scatter(cell.turn_recall+np.linspace(-.10, .10, len(cell)), cell[f],
                        color=COLORS[age], alpha=.7, s=15, label=age)
                ax.set(title=s, xlabel='Recall points', xticks=[0, 2, 4, 6, 7],
                    ylim=(0, np.sqrt(.5) if i == 0 else 1))
                if ax == axes[i, 0]: ax.set_ylabel(LABELS[f])
        axes[0, 0].legend(fontsize=7)
        fig.suptitle(version+': raw eligible episodes, descriptive only; deterministic horizontal jitter, no subsampling')
        save(fig, '03_gaze_by_performance')
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        terms = ['Older', 'Recall_center4', 'Older_x_Recall', 'Support_between_10pp', 'Support_within_10pp']
        for ax, f in zip(axes, features):
            sub = t['coefficients'].query('model == "N_quality"')
            sub = sub[sub.feature == f].set_index('term').reindex(terms)
            ax.errorbar(sub.estimate, range(len(terms)), xerr=np.array([sub.estimate-sub.lower_95, sub.upper_95-sub.estimate]), fmt='o', capsize=3)
            ax.axvline(0, color='grey', lw=1); ax.set(yticks=range(len(terms)),
                yticklabels=['Older - Younger at recall 4', 'Recall slope, Younger / point',
                'Older - Younger recall slope', 'Between-person support / 10pp', 'Within-person support / 10pp'],
                xlabel=LABELS[f], title=version+' primary N_quality')
        save(fig, '04_primary_coefficients')
        fig, axes = plt.subplots(2, 6, figsize=(18, 7))
        for i, f in enumerate(features):
            for ax, s in zip(axes[i], stimuli):
                local = support[support.stimulus == s]
                scores = local.loc[local.supported, 'turn_recall'].tolist()
                part = t['age_contrasts'].query('model == "N_quality"')
                part = part[(part.feature == f) & part.turn_recall.isin(scores)].sort_values('turn_recall')
                interval(ax, part, part.turn_recall, '#3978a8')
                ax.axhline(0, color='grey', lw=1); ax.set(title=s, xticks=range(8), xlim=(-.5, 7.5),
                    ylim=limits[f], xlabel='Recall points')
                if ax == axes[i, 0]: ax.set_ylabel('Older - Younger\n'+LABELS[f])
                if not scores: ax.text(.5, .80, 'No local\nsupported cell', transform=ax.transAxes, ha='center', fontsize=8)
        fig.suptitle(version+': one pooled age-by-recall model; context panels show support, not independent estimates')
        save(fig, '05_supported_age_contrasts')
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, f in zip(axes, features):
            sub = t['age_contrasts'][(t['age_contrasts'].feature == f) & (t['age_contrasts'].turn_recall == 4)].set_index('model').reindex(cfg['models'])
            ax.errorbar(sub.estimate, range(len(sub)), xerr=np.array([sub.estimate-sub.lower_95, sub.upper_95-sub.estimate]), fmt='o', capsize=3)
            ax.set(yticks=range(len(sub)), yticklabels=cfg['models'], xlabel='Older - Younger at recall 4: '+LABELS[f])
            ax.axvline(0, color='grey', lw=1)
        fig.suptitle(version+': declared sensitivities; different subsets and adjustment sets target different populations')
        save(fig, '06_specification_sensitivity')
        fig, axes = plt.subplots(2, 3, figsize=(13, 7))
        for row, f in zip(axes, features):
            part = t['residuals'].query('model == "N_quality"'); part = part[part.feature == f]
            row[0].scatter(part.conditional_fitted, part.conditional_residual, s=10, alpha=.6)
            row[0].axhline(0, color='grey', lw=1); row[0].set(xlabel='Conditional fitted', ylabel='Residual\n'+LABELS[f])
            stats.probplot(part.standardized_residual, dist='norm', plot=row[1]); row[1].set(title='Conditional residual QQ')
            indexed = part.merge(r[['media_interval_id', 'turn_recall']], on='media_interval_id', validate='one_to_one')
            for age in COLORS:
                cell = indexed[indexed.age_group == age]
                row[2].scatter(cell.turn_recall+np.linspace(-.12, .12, len(cell)), cell.conditional_residual,
                    color=COLORS[age], s=10, alpha=.5, label=age)
            row[2].axhline(0, color='grey', lw=1); row[2].set(xlabel='Recall points', ylabel='Conditional residual')
        axes[0, 2].legend(fontsize=7); fig.suptitle(version+': diagnostics with outliers retained')
        save(fig, '07_model_diagnostics')
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for ax, f in zip(axes, features):
            part = t['primary_influence']
            part = part[(part.feature == f) & part.term.isin(['Older', 'Recall_center4', 'Older_x_Recall'])]
            maxima = part.groupby('participant').change_in_full_SE.apply(lambda x: max(abs(x)))
            ax.scatter(range(len(maxima)), maxima, s=14)
            ax.set(xlabel='Participant (pseudonymous sorted index)', ylabel='Maximum absolute coefficient change / full SE', title=LABELS[f])
        fig.suptitle(version+': participant-deletion GLS, full variance components held fixed; no exclusions')
        save(fig, '08_participant_influence')
    plt, save = setup(out/'Comparison')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, age in zip(axes, COLORS):
        for j, v in enumerate(cfg['versions']):
            r = registries[v]
            count = [len(r[r.eligible & (r.stimulus == s) & (r.age_group == age)]) for s in stimuli]
            ax.bar(np.arange(6)+(j-.5)*.35, count, .35, label=v)
        ax.set(xticks=range(6), xticklabels=stimuli, ylim=(0, 44), ylabel='Eligible people within stimulus', title=age); ax.legend()
    fig.suptitle('Strict / Flexible coverage: more episodes do not remove selection uncertainty')
    save(fig, '01_policy_coverage')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, f in zip(axes, features):
        for v, color, offset in [('Strict', '#3978a8', -.08), ('Flexible', '#c16c36', .08)]:
            part = pd.DataFrame(tables[v]['age_contrasts']).query('model == "N_quality" and supported')
            part = part[part.feature == f].sort_values('turn_recall')
            interval(ax, part, part.turn_recall, color, v, offset)
        ax.axhline(0, color='grey', lw=1); ax.set(xticks=range(8), xlabel='Recall points with support in >=1 stimulus',
            ylabel='Older - Younger', title=LABELS[f], ylim=limits[f]); ax.legend()
    fig.suptitle('Pointwise conditional contrasts; supported contexts differ across policies (see support tables)')
    save(fig, '02_primary_age_contrasts')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    strict = registries['Strict'].set_index('media_interval_id')
    flex = registries['Flexible'].set_index('media_interval_id').loc[strict.index]
    for ax, f in zip(axes, features):
        common = strict.eligible.to_numpy()
        ax.scatter(strict.loc[common, f], flex.loc[common, f], s=12, alpha=.6)
        low = min(strict.loc[common, f].min(), flex.loc[common, f].min()); high = max(strict.loc[common, f].max(), flex.loc[common, f].max())
        ax.plot([low, high], [low, high], color='grey', lw=1)
        ax.set(xlabel='Strict code0', ylabel='Flexible code0+1', title=f'{LABELS[f]}\nIdentical 226-episode membership')
    save(fig, '03_common_membership_metrics')
    # Identical representatives for both policies; no gaze-value-based case selection.
    r = registries['Strict']; representatives = []
    for age in COLORS:
        person = r[r.age_group == age].groupby('person_alias').agg(captured=('stimulus', 'size'), eligible=('eligible', 'sum'))
        person = person[person.captured == 6].sort_values(['eligible', 'person_alias'], ascending=[False, True])
        representatives.append(person.index[0])
    fig, axes = plt.subplots(2, 2, figsize=(14, 7))
    traces = []
    for i, alias in enumerate(representatives):
        person = r[r.person_alias == alias]
        for ax, phase in zip(axes[i], ['Part1', 'Part2']):
            part = person[person.phase == phase].sort_values('start_us')
            for j, row in enumerate(part.itertuples()):
                other = flex.loc[row.media_interval_id]
                ax.barh(j, (row.stop_us-row.start_us)/1e6, left=row.start_us/1e6,
                    color=COLORS[row.age_group], alpha=.65)
                ax.text((row.start_us+row.stop_us)/2e6, j+.18,
                    f'{row.stimulus}: {int(row.turn_recall)}/7; S:{int(row.eligible)} F:{int(other.eligible)}', ha='center', fontsize=8)
                traces.append({'person_alias': alias, 'candidate_code': row.candidate_code,
                    'age_group': row.age_group, 'stimulus': row.stimulus, 'phase': phase,
                    'media_interval_id': row.media_interval_id, 'recording_id': row.recording_id,
                    'native_participant_id': row.native_participant_id, 'parquet_path': row.parquet_path,
                    'start_us': row.start_us, 'stop_us': row.stop_us,
                    'observed_block_position': row.observed_block_position, 'turn_recall': int(row.turn_recall),
                    'recall_source_file': row.recall_source_file, 'recall_source_field': row.recall_source_field,
                    'recall_source_csv_record_ordinal': row.recall_source_csv_record_ordinal,
                    'strict_eligible': bool(row.eligible), 'flexible_eligible': bool(other.eligible)})
            ax.set(title=f'{person.age_group.iloc[0]} {alias}: {phase}', yticks=[], xlabel='Native recording-relative time (s)', ylim=(-.6, 3))
    fig.suptitle('Source-to-episode walkthroughs: most Strict-eligible episodes among complete cases; alias tie-break')
    save(fig, '04_source_linkage_walkthrough')
    from ip8.analysis.preparation import write_table
    write_table(out/'Comparison'/'participant_walkthrough', traces)
