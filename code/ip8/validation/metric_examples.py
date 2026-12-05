"""Transparent illustrative selection and screen-metric reconstruction contracts."""
import numpy as np
import pandas as pd
from ip8.features.spatial import spatial_values


def select_triplets(registered, features, route):
    """Select complete within-person rendering triplets, never association strength."""
    pool = registered[registered.all_four_eligible & (registered.route == route)].copy()
    pool['centrality_sum'] = 0.
    for feature in features:
        grouped = pool.groupby(['age_group', 'condition'])[feature]
        percentiles = (grouped.rank(method='average')-.5)/grouped.transform('count')
        pool['rank_distance_'+feature] = abs(percentiles-.5)
        pool['centrality_sum'] += pool['rank_distance_'+feature]
    candidates = []
    for (age, person), group in pool.groupby(['age_group', 'person_alias']):
        if len(group) != 3 or set(group.condition) != {'A', 'M', 'R'}:
            continue
        candidates.append({'age_group': age, 'person_alias': person, 'route': route,
                           'centrality_distance': float(group.centrality_sum.mean()/len(features)),
                           'mean_support_percent': float(group.overall_support_percent.mean())})
    ranked = pd.DataFrame(candidates).sort_values(
        ['age_group', 'centrality_distance', 'mean_support_percent', 'person_alias'],
        ascending=[True, True, False, True])
    if set(ranked.age_group) != {'Younger', 'Older'}:
        raise ValueError('No complete Strict triplet in both ages; do not silently change selection')
    winners = ranked.groupby('age_group', sort=False).head(1)
    selected = pool[pool.person_alias.isin(winners.person_alias)].copy()
    selected['condition_order'] = selected.condition.map({'A': 0, 'M': 1, 'R': 2})
    selected = selected.sort_values(['age_group', 'condition_order']).drop(columns='condition_order')
    if len(selected) != 6:
        raise ValueError('Selection did not produce exactly six unique episodes')
    return selected, ranked, pool


def occupancy(xy, mask, weights, grid=4):
    """Observed-time occupancy, with exact right/bottom-edge inclusion."""
    x = xy[mask]
    w = weights[mask]
    if not len(x) or w.sum() <= 0:
        raise ValueError('Undefined example occupancy')
    cell = np.minimum((x*grid).astype(int), grid-1)
    counts = np.bincount(cell[:, 1]*grid+cell[:, 0], weights=w, minlength=grid*grid)
    return (counts/counts.sum()).reshape(grid, grid)


def payload(xy, mask, weights, events, t):
    """Centroids are a display derivative, not recovered Tobii fixation coordinates."""
    cloud = xy[mask]
    centroid = np.average(cloud, axis=0, weights=weights[mask])
    positions = []
    for row in events:
        a, b = int(row['start']), int(row['stop'])
        if not (0 <= a < b <= len(t)):
            raise ValueError('Event indices outside source episode')
        if int(t[a]) != row['start_time_us'] or int(t[b-1]) != row['last_sample_time_us']:
            raise ValueError('Saved event clocks do not match current Parquet input')
        if not mask[a:b].all():
            raise ValueError('Candidate event contains unsupported screen coordinates')
        center = np.average(xy[a:b], axis=0, weights=weights[a:b])
        positions.append({'event_start': a, 'event_stop': b, 'x': float(center[0]), 'y': float(center[1]),
                          'duration_ms': row['duration_ms'], 'censored': row['censored']})
    complete = [r['duration_ms'] for r in positions if not r['censored']]
    return {'xy': xy, 'mask': mask, 'weights': weights, 'centroid': centroid,
            'occupancy': occupancy(xy, mask, weights), 'events': positions,
            'mean_fixation_duration_ms': float(np.mean(complete)) if complete else None,
            **spatial_values(xy, mask, weights)}


def movie_to_screen(source_pixels, movie, display):
    """Metadata-only transform; it does not establish display frame synchronization."""
    source = np.asarray(source_pixels, dtype=float)
    return np.column_stack([(movie['X']+source[:, 0]*movie['Width']/movie['source_width'])/display['display_width_px'],
                            (movie['Y']+source[:, 1]*movie['Height']/movie['source_height'])/display['display_height_px']])
