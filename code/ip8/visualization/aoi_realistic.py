"""Display paired AOI estimates, coverage and rendering contrasts."""

import numpy as np
import pandas as pd

from ip8.visualization.phase4 import setup


def order(name):
    for prefix in ('Route', 'Build', 'B', 'T'):
        if name.startswith(prefix):
            return ('Route', 'Build', 'B', 'T').index(prefix), int(''.join(filter(str.isdigit, name)) or 0)
    return 4, 0


def forest(ax, rows, aoi_ids, labels, colors, offsets, limit=None):
    for (name, items), label, color, offset in zip(rows, labels, colors, offsets):
        frame = items.set_index('aoi_id').reindex(aoi_ids)
        for index, row in enumerate(frame.itertuples()):
            if not np.isfinite(row.effect):
                continue
            x = row.effect
            low, high = row.lower_95, row.upper_95
            ypos = index + offset
            if limit is not None:
                x, low, high = np.clip((x, low, high), -limit, limit)
                if row.lower_95 < -limit:
                    ax.plot(-limit, ypos, marker='<', ms=4, color=color, clip_on=False)
                if row.upper_95 > limit:
                    ax.plot(limit, ypos, marker='>', ms=4, color=color, clip_on=False)
            ax.errorbar(x, ypos, xerr=[[x - low], [high - x]], fmt='o', color=color, ms=3.5,
                        capsize=2, label=label if index == np.flatnonzero(frame.effect.notna())[0] else None)
    ax.axvline(0, lw=.8, color='#888888')
    ax.set(yticks=np.arange(len(aoi_ids)), yticklabels=[x.split(':')[1] for x in aoi_ids],
           ylim=(len(aoi_ids)-.5, -.5))


def figures(out, effects, pairs, coverage):
    plt, save = setup(out)
    nominal = effects.query('view == "paired_primary"')
    recall = nominal[nominal.contrast.ne('dwell_change') & nominal.status.eq('estimated')]
    if len(recall):
        bounds = np.abs(recall[['lower_95', 'upper_95']].to_numpy()).ravel()
        recall_limit = max(2., float(np.ceil(np.quantile(bounds, .9))))
    else:
        recall_limit = 2.
    ids = {route: sorted(nominal[nominal.aoi_id.str.startswith(route + ':')].aoi_id.unique(),
                         key=lambda k: order(k.split(':')[1])) for route in ('P1', 'P2')}
    colors = ['#346e96', '#ad5e35']
    dwell = nominal[nominal.contrast.eq('dwell_change')]
    dwell_limit = max(5., 1.1 * max(abs(dwell.lower_95.min()), abs(dwell.upper_95.max())))
    for route, aoi_ids in ids.items():
        view = nominal[nominal.aoi_id.isin(aoi_ids)]
        fig, axes = plt.subplots(1, 3, figsize=(14, 7.8))
        d = view[view.contrast.eq('dwell_change')]
        forest(axes[0], list(d.groupby('policy', sort=False)), list(aoi_ids), ['Strict', 'Flexible'],
               colors, [-.12, .12])
        axes[0].set(title='Change in dwell', xlabel='Realistic − Mixed (percentage points)',
                    xlim=(-dwell_limit, dwell_limit))
        slopes = view[view.policy.eq('Strict') & view.contrast.isin(['mixed_slope', 'realistic_slope'])]
        forest(axes[1], list(slopes.groupby('contrast', sort=False)), aoi_ids, ['Mixed', 'Realistic'],
               colors, [-.12, .12], recall_limit)
        axes[1].set(title='Recall association | Strict', xlabel='Recall points per +10 pp dwell',
                    xlim=(-recall_limit, recall_limit))
        c = view[view.contrast.eq('slope_change')]
        forest(axes[2], list(c.groupby('policy', sort=False)), aoi_ids, ['Strict', 'Flexible'],
               colors, [-.12, .12], recall_limit)
        axes[2].set(title='Change in recall association', xlabel='Realistic − Mixed (recall points)',
                    xlim=(-recall_limit, recall_limit))
        for ax in axes:
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                ax.legend(handles, labels, fontsize=8, loc='lower right')
        fig.suptitle(f'{route} | Same-person, same-route AOI comparisons (pointwise 95% intervals)\n'
                     'Arrowheads mark intervals extending beyond the plotted recall scale', fontsize=13)
        save(fig, f'{route}_paired_dwell_and_recall')

    fig, axes = plt.subplots(1, 2, figsize=(12, 7), sharex=True)
    for ax, (route, aoi_ids) in zip(axes, ids.items()):
        c = nominal.query('contrast == "dwell_change"').set_index(['aoi_id', 'policy'])
        columns = [('Strict', 'younger'), ('Strict', 'older'), ('Flexible', 'younger'), ('Flexible', 'older')]
        grid = np.column_stack([c.xs(policy, level='policy').reindex(aoi_ids)[age]
                                for policy, age in columns])
        im = ax.imshow(grid, vmin=0, vmax=42, cmap='Blues', aspect='auto')
        ax.set(title=route, xticks=range(4), xticklabels=['Strict\nYounger', 'Strict\nOlder',
               'Flexible\nYounger', 'Flexible\nOlder'], yticks=range(len(aoi_ids)),
               yticklabels=[x.split(':')[1] for x in aoi_ids])
        for i, j in np.ndindex(grid.shape):
            ax.text(j, i, f'{grid[i,j]:.0f}', ha='center', va='center',
                    color='white' if grid[i,j] > 22 else '#202020', fontsize=8)
    fig.suptitle('Pairs with at least 50% observed-visible time in both renderings')
    save(fig, 'paired_coverage_by_age')
    paired_atlas(out, plt)


def paired_atlas(out, plt):
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import Polygon, Rectangle

    from ip8.analysis.rebecca_rq3_phase3 import sealed
    from ip8.features.aoi import polygon_at
    from ip8.io.studio_aoi import read_studio_aois
    from ip8.io.tables import write_json
    from ip8.visualization.aoi_review import draw, extract

    root = next(path for path in out.parents if (path / 'configs/studies').is_dir())
    atlas, digest = sealed(root / 'runs/2026-11-21_ismini_aoi_review_atlas_v2', 'frames.csv')
    write_json(out / 'atlas_source.json', {atlas.relative_to(root).as_posix(): digest})
    starts = pd.read_csv(atlas)
    windows = pd.read_parquet(out / 'episode_windows.parquet')
    files = windows[['stimulus', 'FileName']].drop_duplicates().set_index('stimulus').FileName
    movies = root / 'Ismini/data/ismini_original_data/Movies'
    index = []
    for stimulus, frames in starts.groupby('stimulus', sort=False):
        route = stimulus[:2]
        objects = {obj['name']: obj for obj in read_studio_aois(root / frames.definition_file.iloc[0])}
        folder = out / 'figures' / 'atlas' / route
        folder.mkdir(parents=True)
        with PdfPages(out / 'figures' / f'{route}_paired_polygon_atlas.pdf') as pdf:
            for row in frames.itertuples():
                pair = [extract('ffmpeg', movies / files[route + render], max(0, row.keyframe_seconds - .021))
                        for render in ('M', 'R')]
                if any(abs(pts - row.keyframe_seconds) > .05 for _, pts in pair):
                    raise ValueError('Displayed video frame differs from annotation time by more than 50 ms')
                vertices, _ = polygon_at(objects[row.aoi_label], [row.keyframe_seconds * 1e6])
                fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
                for ax, label, (rgb, pts) in zip(axes, ('Mixed', 'Realistic'), pair):
                    draw(ax, (rgb, vertices[0], f'{label} video at {pts:.3f} s'), (320, 180, 1600, 900), Polygon, Rectangle)
                fig.suptitle(f'{route}:{row.aoi_label} | Same Mixed polygon at {row.keyframe_seconds:.3f} s', fontsize=14)
                fig.tight_layout()
                pdf.savefig(fig)
                image = folder / (row.aoi_label + '.jpg')
                fig.savefig(image, dpi=133)
                plt.close(fig)
                index.append(dict(route=route, aoi_name=row.aoi_label, keyframe_s=row.keyframe_seconds,
                                  mixed_frame_s=pair[0][1], realistic_frame_s=pair[1][1],
                                  inside_viewport=bool(row.inside_viewport_at_review_resolution), image=image.relative_to(out).as_posix()))
    pd.DataFrame(index).to_csv(out / 'atlas_index.csv', index=False)
