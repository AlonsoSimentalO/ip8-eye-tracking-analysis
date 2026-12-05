"""Measure candidate Mixed-to-Realistic AOIs at the native gaze cadence."""

import numpy as np
import pandas as pd

from ip8.analysis.aoi_phase4 import cumulative_visible, inside_view
from ip8.analysis.event_gate_report import records
from ip8.features.aoi import polygon_at, visible
from ip8.features.episodes import learning_arrays
from ip8.features.spatial import fuse, support_weights
from ip8.studies import Study


def scenarios(cfg):
    yield 'nominal', 0, 0, 0, 1.0
    for distance in cfg['spatial_shifts_px']:
        for axis in ('x', 'y'):
            for value in (-distance, distance):
                yield f'{axis}_{value:+d}px', 0, value if axis == 'x' else 0, value if axis == 'y' else 0, 1.0
    for distance in cfg['temporal_shifts_us']:
        for value in (-distance, distance):
            yield f'time_{value:+d}us', value, 0, 0, 1.0
    for scale in cfg['boundary_scales']:
        yield f'scale_{scale:.2f}', 0, 0, 0, scale


def transform(obj, shift, dx, dy, scale):
    frames = []
    for frame in obj['keyframes']:
        xy = np.asarray(frame['vertices'])
        center = xy.mean(axis=0)
        xy = center + (xy - center) * scale + [dx, dy]
        frames.append({**frame, 'time_us': frame['time_us'] - shift, 'vertices': xy})
    return {**obj, 'keyframes': frames}


def visibility_intervals(obj, rect, end):
    """Use the inherited 1 ms integration grid and store only visibility changes."""
    frames = obj['keyframes']
    knots = np.array([frame['time_us'] for frame in frames])
    active = np.array([frame['active'] for frame in frames])
    edges = np.union1d(np.arange(0, end, 1000), np.r_[knots[(knots > 0) & (knots < end)], end])
    midpoint = (edges[1:] + edges[:-1]) / 2
    index = np.searchsorted(knots, midpoint, side='right') - 1
    candidates = (index >= 0) & active[index]
    mask = np.zeros(len(midpoint), bool)
    polygons, _ = polygon_at(obj, midpoint[candidates])
    mask[candidates] = visible(polygons, rect)
    change = np.r_[True, mask[1:] != mask[:-1]]
    edges = edges[np.r_[change, True]]
    states = mask[change]
    return edges, states, np.r_[0, np.cumsum(np.diff(edges) * states)]


def measure(obj, clock, times, weights, start, stop, views, rect):
    full = float(cumulative_visible(clock, stop) - cumulative_visible(clock, start))
    if full <= 0:
        return {policy: (0., 0., np.nan, np.nan, np.nan) for policy in views}
    begin = np.maximum(times, start)
    finish = np.minimum(times + weights, stop)
    visible_us = cumulative_visible(clock, finish) - cumulative_visible(clock, begin)
    positions = np.flatnonzero(visible_us > 0)
    polygon, active = polygon_at(obj, times[positions])
    observed, dwell = {}, {}
    for policy, (points, supported) in views.items():
        local_valid = supported[positions]
        selected = positions[local_valid]
        hit = active[local_valid] & inside_view(polygon[local_valid], points[selected], rect)
        observed[policy] = float(visible_us[selected].sum())
        dwell[policy] = float(visible_us[selected[hit]].sum())
        if not 0 <= dwell[policy] <= observed[policy] + 1e-6 or observed[policy] > full + 1e-5:
            raise ValueError('Dwell measure does not reconcile with visibility')
    return {policy: (full / 1e6, observed[policy] / 1e6,
                     dwell[policy] / 1e6 if observed[policy] else np.nan,
                     dwell[policy] / observed[policy] if observed[policy] else np.nan,
                     observed[policy] / full) for policy in views}


def extract(root, cfg, episodes, links, definitions, policies, track):
    study = Study(root, 'ismini')
    track(study.manifest_path)
    settings = tuple(scenarios(cfg))
    rect = (320, 180, 1600, 900)
    context = episodes.merge(links.reset_index(drop=True)[['media_interval_id', 'RecordingId', 'movie_start_us',
                             'media_x_px', 'media_y_px', 'FileName', 'width', 'height', 'duration_us']],
                             on='media_interval_id', how='left', validate='one_to_one')
    if (len(context) != 322 or not context.RecordingId.eq(context.recording_id).all()
            or not context.movie_start_us.eq(0).all() or not context.media_x_px.eq(-320).all()
            or not context.media_y_px.eq(-180).all() or not context.width.eq(1920).all()
            or not context.height.eq(1080).all()):
        raise ValueError('Direct transfer requires the verified one-to-one media links and common viewport')
    context['own_end_us'] = np.minimum(context.stop_us - context.start_us, context.duration_us).astype(int)
    context['paired_end_us'] = context.groupby(['person_alias', 'route']).own_end_us.transform('min')
    # An unmatched recording is kept for a contextual estimate on the shared authored duration.
    common_duration = context.groupby('route').duration_us.min()
    context['paired_end_us'] = np.minimum(context.paired_end_us, context.route.map(common_duration)).astype(int)
    source_ends = context[context.condition.eq('M')].groupby('route').duration_us.first().astype(int)
    cache = {}
    for route, objects in definitions.items():
        end = source_ends[route]
        for scenario, shift, dx, dy, scale in settings:
            start = max(0, -shift)
            stop = end - shift
            for obj in objects:
                candidate = transform(obj, shift, dx, dy, scale) if scenario != 'nominal' else obj
                cache[route, scenario, obj['name']] = candidate, visibility_intervals(candidate, rect, stop), start, stop
    rows, baseline, episode_rows = [], [], []
    measure_cols = ['visible_seconds', 'observed_visible_seconds', 'dwell_seconds', 'dwell_fraction', 'local_coverage']
    for index, (episode, recording, data) in enumerate(learning_arrays(study, records(context), track), 1):
        width = recording.geometry['display_width_px']
        height = recording.geometry['display_height_px']
        if (width, height) != (1280, 720):
            raise ValueError('Unexpected recording display geometry')
        t = data['recording_time_us']
        weights, _ = support_weights(t, episode['start_us'], episode['stop_us'])
        times = t - episode['start_us']
        views = {}
        for policy, code in policies.items():
            xy, _, supported, _, _ = fuse(data, recording.geometry, max_validity=code)
            views[policy] = (xy * [width, height] + np.array(rect[:2]), supported)
        route = episode['route']
        for scenario, *_ in settings if episode['condition'] == 'R' else settings[:1]:
            for obj in definitions[route]:
                name = obj['name']
                candidate, clock, start, stop = cache[route, scenario, name]
                result = measure(candidate, clock, times, weights, start, min(stop, episode['paired_end_us']), views, rect)
                common = {key: episode[key] for key in ('media_interval_id', 'person_alias', 'age_group', 'route',
                            'stimulus', 'condition', 'phase', 'observed_block_position', 'turn_recall')}
                common.update(aoi_name=name, aoi_id=f'{route}:{name}', scenario=scenario)
                rows.extend({**common, 'policy': policy, **dict(zip(measure_cols, values))}
                            for policy, values in result.items())
                if episode['condition'] == 'M':
                    full = measure(candidate, clock, times, weights, start, min(stop, episode['own_end_us']), views, rect)
                    baseline.extend({'media_interval_id': common['media_interval_id'], 'aoi_name': name,
                                     'policy': policy, **dict(zip(measure_cols, values))} for policy, values in full.items())
        episode_rows.append({key: episode[key] for key in ('media_interval_id', 'person_alias', 'age_group', 'route', 'stimulus',
                            'own_end_us', 'paired_end_us', 'samples', 'FileName')})
        if index % 40 == 0:
            print(f'Measured {index}/322 learning episodes', flush=True)
    measurements = pd.DataFrame(rows)
    if len(measurements) != 161 * 17 * 2 * (1 + len(settings)):
        raise ValueError('Incomplete cross-rendering AOI inventory')
    measurements['measurement_status'] = np.select(
        [measurements.visible_seconds.eq(0), measurements.observed_visible_seconds.eq(0)],
        ['invisible', 'unobserved'], default='observed')
    measurements['eligible'] = (measurements.visible_seconds.ge(cfg['min_visible_seconds'])
                                & measurements.observed_visible_seconds.ge(cfg['min_observed_seconds'])
                                & measurements.local_coverage.ge(cfg['min_local_coverage']))
    return measurements, pd.DataFrame(baseline), pd.DataFrame(episode_rows)
