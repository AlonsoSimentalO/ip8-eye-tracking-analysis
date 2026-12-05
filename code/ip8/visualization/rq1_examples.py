"""Four-metric recording examples; moving stimulus context never implies gaze alignment."""
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle
from ip8.visualization.phase4 import setup, COLORS
from ip8.visualization.phase5 import forest


NAMES = {'rms_spatial_dispersion': 'Global RMS (normalized screen units)',
         'normalized_grid_entropy': 'Grid entropy (0-1)',
         'temporal_rms_change': 'Temporal RMS change (normalized units)',
         'mean_fixation_duration_ms': 'Mean complete-fixation duration (ms)'}
STYLES = {'A': 'Abstract', 'M': 'Mixed', 'R': 'Realistic'}


def screen(ax):
    ax.set(xlim=(0, 1), ylim=(1, 0), xlabel='Normalized screen x', ylabel='Normalized screen y')
    ax.set_aspect('equal')


def figures(out, cfg, chosen, prepared):
    density_max, cell_max, duration_max, temporal_max = 0., 0., 60., 0.
    for item in prepared.values():
        xy, mask, weights = item['xy'], item['mask'], item['weights']
        count, _, _ = np.histogram2d(xy[mask, 1], xy[mask, 0], bins=32, range=[[0, 1], [0, 1]], weights=weights[mask])
        item['density_percent'] = 100*count/count.sum()
        density_max = max(density_max, item['density_percent'].max())
        cell_max = max(cell_max, item['occupancy'].max()*100)
        duration_max = max(duration_max, max(r['duration_ms'] for r in item['events']))
        temporal_max = max(temporal_max, max(r['rms'] for r in item['bins']))
    for version in cfg['versions']:
        plt, save = setup(out/version)
        for selected in chosen.to_dict('records'):
            key = selected['media_interval_id']
            item = prepared[(key, version)]
            episode, bins = item['episode'], item['bins']
            age, style = episode['age_group'], episode['condition']
            fig = plt.figure(figsize=(13, 12))
            gs = fig.add_gridspec(3, 2, height_ratios=[.64, 1, 1], hspace=.36, wspace=.36)
            context = fig.add_subplot(gs[0, 0])
            context.imshow(item['context'])
            context.axis('off')
            context.set_title('Original movie, middle source frame\nMetadata-implied viewport; CONTEXT ONLY', fontsize=10)
            note = fig.add_subplot(gs[0, 1])
            note.axis('off')
            note.text(0, .96,
                f"{episode['person_alias']} | {episode['recording_alias']} | {episode['phase']}\n"
                f"{episode['stimulus']} | {item['duration_s']:.2f} s | {len(item['xy']):,} native rows\n"
                f"{version}: support {episode['overall_support_percent']:.1f}%\n"
                f"{episode['complete_fixation_events']} complete candidate fixations; "
                f"{episode['censored_fraction']:.1%} censored\n\n"
                "All metric maps below use the complete episode.\n"
                "They are screen-coordinate summaries, not content-locked maps.\n"
                "No gaze is superimposed on this moving-video frame.\n"
                "Example selection is illustrative, not an age-effect test.",
                va='top', fontsize=10, linespacing=1.4)
            rms = fig.add_subplot(gs[1, 0])
            image = rms.imshow(item['density_percent'], extent=[0, 1, 1, 0], origin='upper',
                               cmap='magma', vmin=0, vmax=density_max, interpolation='nearest')
            center = item['centroid']
            rms.scatter(*center, marker='+', c='cyan', s=100, linewidths=2)
            rms.add_patch(Circle(center, item['rms_spatial_dispersion'], fill=False, ec='cyan', lw=1.5, ls='--'))
            screen(rms)
            rms.set_title(f"Global RMS = {item['rms_spatial_dispersion']:.4f}\nWeighted centroid + RMS-radius guide, not a confidence region", fontsize=10)
            fig.colorbar(image, ax=rms, fraction=.046, pad=.04, label='Observed-time occupancy per 32x32 cell (%)')
            entropy = fig.add_subplot(gs[1, 1])
            image = entropy.imshow(item['occupancy']*100, extent=[0, 1, 1, 0], origin='upper',
                                   cmap='viridis', vmin=0, vmax=cell_max, interpolation='nearest')
            for y in range(4):
                for x in range(4):
                    value = item['occupancy'][y, x]*100
                    entropy.text((x+.5)/4, (y+.5)/4, f'{value:.1f}%', ha='center', va='center',
                                 color='white' if value < cell_max*.5 else 'black', fontsize=9)
            screen(entropy)
            entropy.set_title(f"Normalized grid entropy = {item['normalized_grid_entropy']:.4f}\n4x4 observed-time occupancy; geometric cells, not semantic AOIs", fontsize=10)
            fig.colorbar(image, ax=entropy, fraction=.046, pad=.04, label='Observed-time occupancy (%)')
            temporal = fig.add_subplot(gs[2, 0])
            times = (np.arange(10)+.5)*item['duration_s']/10
            values = np.array([r['rms'] for r in bins])
            temporal.axvspan(0, .3*item['duration_s'], color='#3978a8', alpha=.12)
            temporal.axvspan(.7*item['duration_s'], item['duration_s'], color='#c16c36', alpha=.12)
            temporal.plot(times, values, '-o', c=COLORS[age], label='Within-bin RMS')
            temporal.hlines(values[:3].mean(), 0, .3*item['duration_s'], color='#3978a8', lw=2, label='Early mean')
            temporal.hlines(values[-3:].mean(), .7*item['duration_s'], item['duration_s'], color='#c16c36', lw=2, label='Late mean')
            temporal.set(xlim=(0, item['duration_s']), ylim=(0, temporal_max*1.12), xlabel='Seconds from episode start',
                         ylabel='Within-bin RMS (normalized units)',
                         title=f"Temporal RMS change = {episode['temporal_rms_change']:+.4f}\nLate-three-bin mean minus early-three-bin mean")
            support = temporal.twinx()
            support.plot(times, [r['support_percent'] for r in bins], ':', color='gray', alpha=.7)
            support.set(ylim=(0, 105), ylabel='Bin support (%)', yticks=[0, 50, 100])
            temporal.legend(fontsize=8, loc='lower left')
            fixation = fig.add_subplot(gs[2, 1])
            complete = [r for r in item['events'] if not r['censored']]
            censored = [r for r in item['events'] if r['censored']]
            if censored:
                fixation.scatter([r['x'] for r in censored], [r['y'] for r in censored], c='#aaa', s=12, marker='x', alpha=.5)
            durations = np.array([r['duration_ms'] for r in complete])
            image = fixation.scatter([r['x'] for r in complete], [r['y'] for r in complete],
                                     s=durations*.13, c=durations, cmap='plasma', norm=LogNorm(60, duration_max),
                                     alpha=.7, edgecolors='black', linewidths=.2)
            screen(fixation)
            fixation.set_title(f"Mean complete-fixation duration = {item['mean_fixation_duration_ms']:.1f} ms\nScreen centroids; marker area = duration; gray crosses = censored", fontsize=10)
            fig.colorbar(image, ax=fixation, fraction=.046, pad=.04, label='Candidate event duration (ms; logarithmic color)')
            fig.suptitle(f"{age} | {STYLES[style]} | {version} | {episode['person_alias']} | route {episode['route']}", fontsize=15)
            fig.text(.5, .01, 'Every eligible source row/event is used; all spatial maps share screen axes. '
                     'Fixation centroids are visualization derivatives, not recovered Tobii coordinates.', ha='center', fontsize=8)
            save(fig, age+'_'+STYLES[style])


def comparisons(out, cfg, registries, combined, chosen, prepared, coverage):
    folder = out/'Comparison'
    folder.mkdir()
    plt, save = setup(folder)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    terms = ['Older', 'MRT_z', 'VSM_z', 'Mixed', 'Realistic', 'Route_P2']
    for ax, feature in zip(axes.flat, cfg['features']):
        for version, color, offset in [('Strict', '#3978a8', -.12), ('Flexible', '#c16c36', .12)]:
            records = combined['coefficients']
            rows = records[(records.feature == feature) & (records.version == version) & (records.model == 'M3_quality')]
            forest(ax, rows.to_dict('records'), terms, NAMES[feature], color, offset, version)
        ax.set_ylim(len(terms)-.4, -.6)
        ax.set_xlabel('Estimate and pointwise 95% interval; panel-specific units')
        ax.legend(fontsize=8)
    fig.suptitle('Consolidated primary associations: separate endpoints and selected cohorts')
    save(fig, '01_primary_associations')
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, feature in zip(axes.flat, cfg['features']):
        for age in ['Younger', 'Older']:
            group = chosen[chosen.age_group == age].sort_values('condition')
            order = [next(r for r in group.to_dict('records') if r['condition'] == c) for c in ['A', 'M', 'R']]
            for version, marker, ls in [('Strict', 'o', '-'), ('Flexible', 's', '--')]:
                values = [prepared[(r['media_interval_id'], version)]['episode'][feature] for r in order]
                ax.plot(range(3), values, marker=marker, ls=ls, color=COLORS[age], label=age+' '+order[0]['person_alias']+' '+version)
        ax.set_xticks(range(3), ['Abstract', 'Mixed', 'Realistic'])
        ax.set(ylabel=NAMES[feature])
        ax.legend(fontsize=7)
    fig.suptitle('Same two people / same six episodes; illustrative, not a group comparison')
    save(fig, '02_selected_values')
    flags = {cfg['features'][0]: 'global_eligible', cfg['features'][1]: 'global_eligible',
             cfg['features'][2]: 'temporal_eligible', cfg['features'][3]: 'fixation_eligible'}
    groups = [(a, c) for a in ['Younger', 'Older'] for c in ['A', 'M', 'R']]
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    for ax, feature in zip(axes.flat, cfg['features']):
        for version, color, shift in [('Strict', '#3978a8', -.17), ('Flexible', '#c16c36', .17)]:
            reg = registries[version]
            eligible = reg[reg[flags[feature]]]
            values = [eligible[(eligible.age_group == age) & (eligible.condition == c)][feature].to_numpy() for age, c in groups]
            boxes = ax.boxplot(values, positions=np.arange(6)+shift, widths=.28, patch_artist=True,
                               manage_ticks=False, showfliers=True)
            for patch in boxes['boxes']:
                patch.set(facecolor=color, alpha=.3)
        for i, (age, style) in enumerate(groups):
            row = chosen[(chosen.age_group == age) & (chosen.condition == style)].iloc[0]
            ax.scatter(i, row[feature], marker='*', s=100, c='black', zorder=5)
        ax.set_xticks(range(6), [age[0]+'-'+style for age, style in groups])
        ax.set(ylabel=NAMES[feature])
    fig.suptitle('All eligible episode distributions: Strict left / Flexible right; stars = selected Strict examples')
    save(fig, '03_all_episode_distributions')
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    for ax, feature in zip(axes.flat, cfg['features']):
        for version, color, shift in [('Strict', '#3978a8', -.17), ('Flexible', '#c16c36', .17)]:
            values = [coverage[(coverage.feature == feature) & (coverage.version == version) &
                               (coverage.age_group == age) & (coverage.condition == style)].eligible_episodes.iloc[0] for age, style in groups]
            ax.bar(np.arange(6)+shift, values, width=.32, color=color, label=version)
        ax.set_xticks(range(6), [age[0]+'-'+style for age, style in groups])
        ax.set(title=NAMES[feature], ylabel='Eligible episodes, not independent people')
        ax.legend(fontsize=8)
    fig.suptitle('Analysis support across metrics; original captured registry remains 483 episodes')
    save(fig, '04_coverage')
    fig, axes = plt.subplots(2, 2, figsize=(15, 7))
    full = registries['Strict']
    for row_index, age in enumerate(['Younger', 'Older']):
        person = chosen[chosen.age_group == age].person_alias.iloc[0]
        for ax, phase in zip(axes[row_index], ['Part1', 'Part2']):
            local = full[(full.person_alias == person) & (full.phase == phase)].sort_values('start_us')
            for row in local.to_dict('records'):
                selected = row['route'] == cfg['example_route']
                start, stop = row['start_us']/1e6, row['stop_us']/1e6
                ax.broken_barh([(start, stop-start)], (.3, .4), facecolors=COLORS[age] if selected else '#ccc')
                ax.text((start+stop)/2, .83, row['stimulus'], ha='center', fontsize=9)
                ax.text((start+stop)/2, .15, row['media_interval_id'][:8], ha='center', fontsize=7)
            ax.set(xlabel='Native recording-relative seconds', yticks=[], ylim=(0, 1.2),
                   title=age+' '+person+' / '+phase+' / '+local.recording_alias.iloc[0])
    fig.suptitle('Observed participant timelines: selected P1 episodes colored, other route gray; gaps unassigned')
    save(fig, '05_participant_timelines')
