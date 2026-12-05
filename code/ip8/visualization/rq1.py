"""Descriptive figures for score linkage and existing quality, not gaze features."""
from pathlib import Path
import os
import numpy as np


def render(out, config, people, grid, person_style, summary):
    out = Path(out); folder = out/'figures'; folder.mkdir()
    os.environ.setdefault('MPLCONFIGDIR', str(out/'.matplotlib_cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    colors = {'Younger': '#3978a8', 'Older': '#c16c36'}
    groups = list(config['expected_groups'])

    def save(fig, name):
        for kind in ['png', 'svg', 'pdf']:
            fig.savefig(folder/(name+'.'+kind), dpi=170, bbox_inches='tight')
        plt.close(fig)

    ordered = sorted(people, key=lambda p: (groups.index(p['age_group']), p['candidate_code']))
    lookup = {(r['candidate_code'], r['stimulus']): r for r in grid}
    matrix = np.array([[lookup[p['candidate_code'], s].get('availability_percent', np.nan)
                        for s in config['expected_stimuli']] for p in ordered], dtype=float)
    fig, ax = plt.subplots(figsize=(10, 17))
    cmap = plt.get_cmap('viridis').copy(); cmap.set_bad('#d5d5d5')
    image = ax.imshow(np.ma.masked_invalid(matrix), aspect='auto', vmin=0, vmax=100, cmap=cmap)
    for i in range(len(ordered)):
        for j in range(len(config['expected_stimuli'])):
            value = matrix[i, j]
            ax.text(j, i, f'{value:.0f}' if np.isfinite(value) else 'NA', ha='center', va='center', fontsize=6,
                    color='white' if np.isfinite(value) and value < 50 else 'black')
    ax.set_yticks(range(len(ordered)), [p['person_alias']+' '+p['age_group'][0] for p in ordered], fontsize=7)
    ax.set_xticks(range(6), config['expected_stimuli']); ax.axhline(config['expected_groups']['Younger']-.5, color='white', lw=2)
    ax.set_title('Supplied-score cohort: observed learning-episode support\nGray = no strictly mapped interval; no quality exclusion applied')
    fig.colorbar(image, ax=ax, label='Any validity-0 finite gaze / native interval samples (%)', fraction=.035)
    save(fig, '01_participant_episode_coverage')

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for j, field in enumerate(config['scores']):
        bounds = config['scores'][field]; bins = np.arange(bounds['minimum']-.5, bounds['maximum']+4, 4)
        values = [[p[field] for p in people if p['age_group'] == g] for g in groups]
        for g, v in zip(groups, values):
            axes[0, j].hist(v, bins=bins, histtype='step', lw=2, label=f'{g} (n={len(v)})', color=colors[g])
        axes[0, j].set(xlabel=field+' (supplied points)', ylabel='Participants', title='Fixed 4-point bins; same edges for both groups')
        axes[0, j].legend(frameon=False)
        axes[1, j].boxplot(values, tick_labels=groups, showfliers=False)
        for k, (g, v) in enumerate(zip(groups, values), 1):
            x = k+np.linspace(-.12, .12, len(v))
            axes[1, j].scatter(x, v, s=16, alpha=.65, color=colors[g])
        axes[1, j].set(ylabel=field+' (supplied points)', title='Every participant retained; points offset for visibility')
    fig.suptitle('Historical supplied ability scores, not independently rescored'); fig.tight_layout()
    save(fig, '02_MRT_VSM_distributions')

    fig, ax = plt.subplots(figsize=(8, 6))
    for g in groups:
        local = [p for p in people if p['age_group'] == g]
        ax.scatter([p['MRT40'] for p in local], [p['VSM24'] for p in local], label=f'{g} (n={len(local)})',
                   marker='o' if g == 'Younger' else '^', alpha=.65, s=42, color=colors[g])
    overlap = summary['score_overlap']; x = overlap['MRT40']; y = overlap['VSM24']
    ax.add_patch(Rectangle((x['lower'], y['lower']), x['upper']-x['lower'], y['upper']-y['lower'],
                           fill=False, linestyle='--', edgecolor='#555', label='Common marginal-range rectangle'))
    ax.set(xlabel='MRT40 supplied points', ylabel='VSM24 supplied points',
           title='Age and ability: observed score support\nRange overlap does not establish adequate density, equivalence or causal separation')
    ax.legend(frameon=False); fig.tight_layout(); save(fig, '03_age_ability_joint_support')

    fig, ax = plt.subplots(figsize=(11, 6)); boxes = []; labels = []
    selected = []
    for style in config['styles']:
        for g in groups:
            local = [r for r in person_style if r['age_group'] == g and r['condition'] == style]
            selected.append((g, local)); boxes.append([r['availability_percent'] for r in local]); labels.append(f'{style}\n{g}\nn={len(local)}')
    ax.boxplot(boxes, tick_labels=labels, showfliers=False)
    for i, (g, local) in enumerate(selected, 1):
        for offset, r in zip(np.linspace(-.12, .12, len(local)), local):
            ax.scatter(i+offset, r['availability_percent'], s=23 if r['captured_routes'] < 2 else 13,
                       marker='D' if r['captured_routes'] < 2 else 'o', color=colors[g], alpha=.6)
    ax.set(ylim=(-2, 102), ylabel='Any code-0 finite gaze (% of captured native rows)',
           title='Quality by age and style: one summary per person/style\nDiamond = one captured route; others have two. No coverage cutoff applied.')
    fig.tight_layout(); save(fig, '04_quality_by_age_style')

    fig, axes = plt.subplots(2, 3, figsize=(13, 8), sharey=True)
    bycode = {p['candidate_code']: p for p in people}
    for i, field in enumerate(config['scores']):
        for j, (style, title) in enumerate(config['styles'].items()):
            ax = axes[i, j]
            for g in groups:
                local = [r for r in person_style if r['condition'] == style and r['age_group'] == g]
                ax.scatter([bycode[r['candidate_code']][field] for r in local], [r['availability_percent'] for r in local],
                           s=24, alpha=.65, marker='o' if g == 'Younger' else '^', color=colors[g], label=g)
            ax.set(xlabel=field+' supplied points', title=title, ylim=(-2, 102))
            if j == 0: ax.set_ylabel('Any code-0 finite gaze (%)')
    axes[0, 0].legend(frameon=False)
    fig.suptitle('Measurement support versus supplied ability: descriptive diagnostics\nNative-sample weighting within person/style; no fitted association or eligibility selection')
    fig.tight_layout(); save(fig, '05_quality_vs_ability')

    # Fixed ordinary cases from each group, not selected for favorable values.
    cases = ['Y01', 'O01']; style_colors = {'A': '#3978a8', 'M': '#58a379', 'R': '#c16c36'}
    fig, axes = plt.subplots(4, 1, figsize=(12, 8)); case_rows = []
    for i, code in enumerate(cases):
        for j, phase in enumerate(['Part1', 'Part2']):
            ax = axes[2*i+j]
            rows = sorted([r for r in grid if r['candidate_code'] == code and r['captured'] and r['phase'] == phase], key=lambda r: r['start_us'])
            for row in rows:
                start = row['start_us']/1e6; duration = (row['stop_us']-row['start_us'])/1e6
                ax.barh(0, duration, left=start, color=style_colors[row['condition']], height=.45)
                ax.text(start+duration/2, 0, row['stimulus'], ha='center', va='center', color='white')
                case_rows.append(row)
            ax.set_yticks([]); ax.set(xlabel='Native recording-relative seconds',
                                     title=f"{code} / {phase} / {rows[0]['recording_alias']} - other capture remains uncolored")
            ax.set_xlim(left=0)
    fig.suptitle('Observed learning intervals for fixed illustrative cases\nEach panel is a different recording clock; gaps are not filled')
    fig.tight_layout(); save(fig, '06_observed_case_timelines')
    from ip8.io.tables import write_csv
    write_csv(out/'phase1/case_interval_walkthroughs.csv', case_rows)
