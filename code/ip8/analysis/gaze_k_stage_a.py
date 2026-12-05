"""Validate event pairing and centroid displacement before deriving K."""

import numpy as np
import pandas as pd

from ip8.analysis.rebecca_rq3_phase3 import save_table
from ip8.features.events import angle, projection, runs_of_labels
from ip8.io.tables import load_json
from ip8.validation.event_metrics import reference_events
from ip8.visualization.phase4 import setup


def triples(events):
    """Yield complete fixation–saccade–fixation triplets without unclassified gaps."""
    for left, move, right in zip(events, events[1:], events[2:]):
        if (left['type'] == 1 and move['type'] == 2 and right['type'] == 1
                and left['stop'] == move['start'] and move['stop'] == right['start']
                and not any(item['censored'] for item in (left, move, right))):
            yield left, move, right


def error_summary(reference, candidate):
    first, second = np.asarray(reference, float), np.asarray(candidate, float)
    mask = np.isfinite(first) & np.isfinite(second)
    if not mask.any():
        return {'pairs': 0}
    residual = second[mask] - first[mask]
    delta = abs(residual)
    return {'pairs': int(mask.sum()), 'MAE_deg': float(delta.mean()), 'median_absolute_error_deg': float(np.median(delta)),
            'p95_absolute_error_deg': float(np.quantile(delta, .95)), 'median_signed_error_deg': float(np.median(residual)),
            'within_0_1_deg': float(np.mean(delta <= .1)),
            'pearson_r': float(np.corrcoef(first[mask], second[mask])[0, 1]) if mask.sum() > 1 else None}


def strict_vectors(data, events, settings):
    """Separate time continuity, eye continuity and event timing from extracted angles."""
    gaze, eye, valid, eye_mask, _ = data
    time, gap = settings
    for left, move, right in triples(events):
        a, d = left['start'], right['stop']
        if (not valid[a:d].all() or np.any(eye_mask[a:d] != eye_mask[a])
                or np.any(np.diff(time[a:d]) > gap)):
            continue
        origin = np.median(eye[a:d], axis=0)
        first = np.mean(gaze[a:left['stop']], axis=0)
        second = np.mean(gaze[right['start']:d], axis=0)
        yield left, move, right, origin, first, second


def event_key(event):
    return event['start'], event['stop'], event['type']


def candidate_matches(rows):
    return {(row.reference_start, row.reference_stop, 1 if row.type == 'fixation' else 2):
            (row.candidate_start, row.candidate_stop, 1 if row.type == 'fixation' else 2)
            for row in rows.itertuples() if not row.censored_candidate and not row.censored_reference}


def stage_a_k(frame, out, stem, min_bin, min_route, discovery_only=True):
    """Freeze a named technical reference and retain a within-episode shape sensitivity."""
    scale = []
    score = frame.copy()
    if score.empty:
        return 0
    eligible = score.groupby(['episode', 'policy']).amplitude_deg.transform('size').ge(min_route)
    score['minimum_episode_pairs_met'] = eligible
    for policy, rows in frame.groupby('policy'):
        ref = rows[rows.split.eq('discovery')] if discovery_only else rows
        center = ref[['duration_ms', 'amplitude_deg']].mean()
        sd = ref[['duration_ms', 'amplitude_deg']].std(ddof=1)
        if not sd.gt(0).all():
            raise ValueError('K reference has undefined scale')
        selected = score.policy.eq(policy)
        d, a = (score.loc[selected, ['duration_ms', 'amplitude_deg']] - center).divide(sd).to_numpy().T
        score.loc[selected, 'k_fixed_pilot_reference'] = d - a
        if 'boundary_local_amplitude_deg' in score:
            score.loc[selected, 'k_boundary_local_reference'] = d - (score.loc[selected, 'boundary_local_amplitude_deg']
                                                                      - center.amplitude_deg) / sd.amplitude_deg
        scale.append({'policy': policy, 'reference': 'fixed_discovery_pool' if discovery_only else 'within_study_descriptive',
                      'pairs': len(ref), 'episodes': ref.episode.nunique(), 'duration_mean_ms': center.duration_ms,
                      'duration_sd_ms': sd.duration_ms, 'amplitude_mean_deg': center.amplitude_deg, 'amplitude_sd_deg': sd.amplitude_deg})
    groups = ['episode', 'policy']
    columns = ['duration_ms', 'amplitude_deg']
    moments = score.groupby(groups)[columns]
    z = (score[columns] - moments.transform('mean')) / moments.transform('std').replace(0, np.nan)
    score['k_within_episode'] = z.duration_ms - z.amplitude_deg
    averages = score.groupby(groups).k_within_episode.mean().dropna()
    np.testing.assert_allclose(averages, 0, atol=1e-12, rtol=0)
    aggregates = dict(pairs=('amplitude_deg', 'size'), mean_amplitude_deg=('amplitude_deg', 'mean'),
                      mean_fixation_ms=('duration_ms', 'mean'), k_fixed=('k_fixed_pilot_reference', 'mean'),
                      k_within_episode=('k_within_episode', 'mean'))
    if 'k_boundary_local_reference' in score:
        aggregates['k_boundary_local'] = ('k_boundary_local_reference', 'mean')
    bins = score.groupby(groups + ['bin']).agg(**aggregates).reset_index()
    index = score[groups].drop_duplicates().merge(pd.DataFrame({'bin': range(1, 11)}), how='cross')
    bins = index.merge(bins, on=groups + ['bin'], how='left', validate='one_to_one')
    bins['pairs'] = bins.pairs.fillna(0).astype(int)
    bins['minimum_bin_pairs_met'] = bins.pairs.ge(min_bin)
    save_table(out, f'{stem}_pairs', score)
    save_table(out, f'{stem}_bins', bins)
    save_table(out, f'{stem}_scaling', pd.DataFrame(scale))
    return len(score)


def ismini_reference(root, out, cfg, track, prior):
    source = cfg['ismini_event_reference']
    manifest = load_json(prior(source, 'references/reference_manifest.json'))
    geometry = load_json(prior(source, 'media_geometry_reference.json'))
    validation = load_json(prior(source, 'protocol_before_detector_validation.json'))
    matches = pd.read_parquet(prior(source, 'event_matches.parquet')).query('detector == "IVT_default_conservative"')
    export, reconstructed, inventory, cadence = [], [], [], []
    views = {name: settings['max_validity'] for name, settings in cfg['policies'].items()}
    for m in manifest['segments']:
        with np.load(prior(source, 'references/' + m['file'])) as z:
            data = dict(z.items())
        ref = reference_events(data)
        times = data['recording_time_us']
        display = m['geometry']
        offset = geometry[m['part']]
        key = m['part'] + '_' + m['recording_alias']
        split = 'discovery' if m['candidate_person'] in validation['reference_discovery_people'] else 'heldout'
        for policy, code in views.items():
            context = {'episode': key, 'person_alias': m['candidate_person'], 'policy': policy,
                       'split': split, 'condition': 'Mixed', 'age_group': 'Older'}
            vectors = projection(data, display, code)
            with np.load(prior(source, f'reference_predictions/{key}_{policy}_IVT_default_conservative.npz')) as z:
                labels = z['labels']
            candidate_events = [{'start': a, 'stop': b, 'type': label, 'censored': a == 0 or b == len(times),
                                 'duration_ms': (times[b-1] - times[a]) / 1000} for a, b, label in runs_of_labels(labels, times)]
            candidates = {tuple(event_key(e) for e in (first, move, last)): float(angle(x - origin, y - origin))
                          for first, move, last, origin, x, y in strict_vectors(vectors, candidate_events, (times, 5000))}
            match_rows = matches[(matches.part == m['part']) & (matches.recording_alias == m['recording_alias'])
                                 & (matches.version == policy)]
            mapped = candidate_matches(match_rows)
            count = 0
            supported_refs = 0
            for first, move, last, origin, a, b in strict_vectors(vectors, ref, (times, 5000)):
                points, amplitude = [], []
                for event in (first, last):
                    s = slice(event['start'], event['stop'])
                    x = data['FixationPointX (MCSpx)'][s]
                    y = data['FixationPointY (MCSpx)'][s]
                    value = np.unique(data['SaccadicAmplitude'][s][np.isfinite(data['SaccadicAmplitude'][s])])
                    if not np.isfinite(x).any() or not np.isfinite(y).any() or len(value) != 1:
                        break
                    points.append(np.array([(np.nanmedian(x) + offset['MediaPosX (ADCSpx)']) / display['display_width_px'] * display['tracking_width_mm'],
                                            (1 - (np.nanmedian(y) + offset['MediaPosY (ADCSpx)']) / display['display_height_px']) * display['tracking_height_mm'], 0.]))
                    amplitude.append(float(value[0]))
                if len(points) != 2 or min(amplitude) < 0:
                    continue
                supported_refs += 1
                amplitude_before, amplitude_after = amplitude
                exact_angle = float(angle(points[0] - origin, points[1] - origin))
                elapsed = (times[first['start']] - times[0]) / (times[-1] - times[0] + np.median(np.diff(times)))
                row = {**context, 'source_fixation': first['reference_index'], 'next_fixation': last['reference_index'],
                       'saccade_index': move['reference_index'], 'duration_ms': first['duration_ms'],
                       'amplitude_deg': amplitude_after, 'amplitude_on_source_fixation_deg': amplitude_before,
                       'fixed_export_centroid_angle_deg': exact_angle,
                       'native_sample_centroid_same_labels_deg': float(angle(a - origin, b - origin)),
                       'bin': min(10, int(elapsed * 10) + 1)}
                export.append(row)
                keys = tuple(mapped.get(event_key(e)) for e in (first, move, last))
                amp = candidates.get(keys)
                if amp is not None:
                    count += 1
                    reconstructed.append({**row, 'native_detected_amplitude_deg': amp,
                                          'native_detected_duration_ms': (times[keys[0][1]-1] - times[keys[0][0]]) / 1000})
                if np.isfinite(row['native_sample_centroid_same_labels_deg']):
                    for phase in range(5):
                        x = np.arange(first['start'] + (phase - first['start']) % 5, first['stop'], 5)
                        y = np.arange(last['start'] + (phase - last['start']) % 5, last['stop'], 5)
                        if not len(x) or not len(y):
                            continue
                        med = np.median(vectors[1][np.r_[x, y]], axis=0)
                        reduced = float(angle(vectors[0][x].mean(axis=0) - med, vectors[0][y].mean(axis=0) - med))
                        cadence.append({**context, 'phase': phase, 'amplitude_300Hz_deg': row['native_sample_centroid_same_labels_deg'],
                                        'amplitude_subsampled_deg': reduced})
            inventory.append({**context, 'explicit_reference_triplets': sum(1 for _ in triples(ref)),
                              'reference_qualified_triplets': supported_refs, 'detected_qualified_triplets': len(candidates),
                              'fully_matched_triplets': count})
    evidence, hits, counts = pd.DataFrame(export), pd.DataFrame(reconstructed), pd.DataFrame(inventory)
    held = evidence.split.eq('heldout')
    comparison = []
    direction, transfer = {}, {}
    for policy in views:
        e = evidence[held & evidence.policy.eq(policy)]
        arrival = error_summary(e.amplitude_deg, e.fixed_export_centroid_angle_deg)
        departure = error_summary(e.amplitude_on_source_fixation_deg, e.fixed_export_centroid_angle_deg)
        comparison.extend([{**summary, 'policy': policy, 'comparison': label} for label, summary in
                           [('amplitude_on_arrival_fixation', arrival), ('amplitude_on_departure_fixation', departure),
                            ('native_sample_centroids_with_export_labels', error_summary(e.amplitude_deg, e.native_sample_centroid_same_labels_deg))]])
        t = cfg['export_direction_gate']
        direction[policy] = (arrival['median_absolute_error_deg'] <= t['median_error_deg']
                             and arrival['p95_absolute_error_deg'] <= t['p95_error_deg']
                             and arrival['MAE_deg'] <= (1 - t['relative_mae_improvement']) * departure['MAE_deg'])
        h = hits.query('split == "heldout" and policy == @policy')
        c = counts.query('split == "heldout" and policy == @policy')
        native = error_summary(h.amplitude_deg, h.native_detected_amplitude_deg)
        native['pair_recall'] = len(h) / c.reference_qualified_triplets.sum()
        native['pair_precision'] = len(h) / c.detected_qualified_triplets.sum()
        comparison.append({'policy': policy, 'comparison': 'native_detected_events', **native})
        t = cfg['native_transfer_gate']
        transfer[policy] = bool(native['pair_recall'] >= t['minimum_pair_recall'] and native['pair_precision'] >= t['minimum_pair_precision']
                            and native.get('median_absolute_error_deg', np.inf) <= t['median_error_deg']
                            and native.get('p95_absolute_error_deg', np.inf) <= t['p95_error_deg'])
    for name, df in [('ismini_export_pairing', evidence), ('native_matched_triplets', hits), ('pair_inventory', counts),
                     ('heldout_agreement', pd.DataFrame(comparison))]:
        save_table(out, name, df)
    coarse = pd.DataFrame(cadence)
    save_table(out, 'fixed_event_subsampling', pd.DataFrame([{ 'policy': policy, 'phase': int(phase),
        **error_summary(f.amplitude_300Hz_deg, f.amplitude_subsampled_deg)} for (policy, phase), f in coarse.groupby(['policy', 'phase'])]))
    k_pairs = stage_a_k(evidence, out, 'historical_k_pilot', cfg['pair_coverage']['minimum_per_temporal_bin'],
                        cfg['pair_coverage']['minimum_episode_pairs']) if all(direction.values()) else 0
    plt, save = setup(out)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True)
    f = evidence.query('split == "heldout" and policy == "Strict"')
    for ax, column, title in zip(axes, ['amplitude_on_source_fixation_deg', 'amplitude_deg'], ['Same fixation row', 'Next fixation row']):
        ax.scatter(f[column], f.fixed_export_centroid_angle_deg, s=5, alpha=.28)
        limit = float(max(f.fixed_export_centroid_angle_deg.max(), f.amplitude_on_source_fixation_deg.max(), f.amplitude_deg.max()))
        ax.plot([0, limit], [0, limit], ls='--', color='#777777')
        ax.set(title=title, xlabel='Exported amplitude (degrees)', ylabel='Between-centroid angle (degrees)')
    save(fig, '01_ismini_saccadic_amplitude_alignment')
    return {'reference_segments': len(manifest['segments']), 'reference_people': evidence.person_alias.nunique(),
            'export_pairing_confirmed_by_policy': direction, 'native_event_transfer_passed_by_policy': transfer,
            'historical_k_pairs_both_policies': k_pairs, 'advance_ismini_event_metrics_to_models': False,
            'manuscript_exact_reproduction': False}


def rebecca_triplets(export, clock):
    kind = export.GazeEventType.map({'Fixation': 1, 'Saccade': 2, 'Unclassified': 0}).to_numpy()
    fix = pd.to_numeric(export.FixationIndex).to_numpy()
    sac = pd.to_numeric(export.SaccadeIndex).to_numpy()
    duration = pd.to_numeric(export.GazeEventDuration).to_numpy()
    number = np.where(kind == 1, fix, np.where(kind == 2, sac, -1))
    if not np.isfinite(number).all() or not export.FixationFilter.eq('I-VT filter').all() or not np.isfinite(kind).all():
        raise ValueError('Historical event identity or fixation filter missing')
    a = np.r_[0, np.flatnonzero((kind[1:] != kind[:-1]) | (number[1:] != number[:-1])) + 1]
    b = np.r_[a[1:], len(kind)]
    typed = kind[a]
    nominal = np.median(np.diff(clock))
    valid = ((a > 0) & (b < len(kind)) & (duration[a] > 0)
             & (np.minimum.reduceat(duration, a) == np.maximum.reduceat(duration, a))
             & (np.abs(duration[a] - (clock[b-1] - clock[a] + nominal) / 1000) <= 2))
    consecutive = np.flatnonzero((typed[:-2] == 1) & (typed[1:-1] == 2) & (typed[2:] == 1))
    ok = valid[consecutive] & valid[consecutive+1] & valid[consecutive+2]
    i = consecutive[ok]
    rows = pd.DataFrame({'lo': a[i], 'start_saccade': a[i+1], 'stop_saccade': a[i+2], 'hi': b[i+2],
                         'duration_ms': duration[a[i]], 'saccade_duration_ms': duration[a[i+1]],
                         'saccade_index': number[a[i+1]]})
    return rows, {'historical_triplets': int(len(consecutive)), 'timing_verified_triplets': int(len(i))}


def rebecca_vectors(data, eyes, pairs, code, geometry, clock, cfg):
    a, movement, landing, b = (pairs[col].to_numpy(int) for col in ('lo','start_saccade','stop_saccade','hi'))
    ok_clock = np.r_[0, np.cumsum(np.r_[0, np.diff(clock) > 25_000])]
    continuous = (ok_clock[b] - ok_clock[a+1]) == 0
    width, height = geometry['tracking_width_mm'], geometry['tracking_height_mm']
    total = []
    for index, side in enumerate(('left', 'right')):
        x, y = (data[f'gaze_{side}_{axis}_mm'] for axis in 'xy')
        eye = eyes[:, index, :]
        valid = ((data['validity_' + side] <= code) & (x >= 0) & (x <= width) & (y >= 0) & (y <= height)
                 & np.isfinite(eye).all(axis=1) & (eye[:, 2] >= 100) & (eye[:, 2] <= 10000))
        count = np.r_[0, np.cumsum(valid)]
        gaze = np.column_stack([x, y, np.zeros(len(x))])
        centers = np.vstack([np.zeros(3), np.cumsum(np.where(valid[:, None], gaze, 0), axis=0)])
        origins = np.vstack([np.zeros(3), np.cumsum(np.where(valid[:, None], eye, 0), axis=0)])
        first_n, second_n = count[movement] - count[a], count[b] - count[landing]
        floor = cfg['minimum_fixation_support']
        qualify = (continuous & (first_n >= floor * (movement - a)) & (second_n >= floor * (b - landing))
                   & ((count[landing] - count[movement]) == (landing - movement)) & valid[movement-1] & valid[landing])
        reference = (origins[b] - origins[a]) / np.maximum(1, count[b] - count[a])[:, None]
        first = (centers[movement] - centers[a]) / np.maximum(1, first_n)[:, None] - reference
        second = (centers[b] - centers[landing]) / np.maximum(1, second_n)[:, None] - reference
        amp = angle(first, second)
        safe_first = first[qualify] / np.linalg.norm(first[qualify], axis=1)[:, None]
        safe_second = second[qualify] / np.linalg.norm(second[qualify], axis=1)[:, None]
        stable = 2 * np.degrees(np.arctan2(np.linalg.norm(safe_first - safe_second, axis=1),
                                           np.linalg.norm(safe_first + safe_second, axis=1)))
        np.testing.assert_allclose(stable, amp[qualify], atol=3e-6, rtol=0)
        # Boundary-local centroids quantify sensitivity to the full-fixation convention.
        left_bound = np.maximum(a, np.searchsorted(clock, clock[movement-1] - 50_000))
        right_bound = np.minimum(b, np.searchsorted(clock, clock[landing] + 50_000, side='right'))
        near_l, near_r = count[movement] - count[left_bound], count[right_bound] - count[landing]
        p = (centers[movement] - centers[left_bound]) / np.maximum(near_l, 1)[:, None] - reference
        q = (centers[right_bound] - centers[landing]) / np.maximum(near_r, 1)[:, None] - reference
        local = angle(p, q)
        total.append((np.where(qualify, amp, np.nan), np.where(qualify & (near_l > 0) & (near_r > 0), local, np.nan)))
    left, right = (item[0] for item in total)
    count = np.isfinite(left).astype(int) + np.isfinite(right).astype(int)
    both = count == 2
    amplitude = np.divide(np.nansum([left, right], axis=0), count, out=np.full(len(count), np.nan), where=count > 0)
    al, ar = (item[1] for item in total)
    local_count = np.isfinite(al).astype(int) + np.isfinite(ar).astype(int)
    local = np.divide(np.nansum([al, ar], axis=0), local_count, out=np.full(len(count), np.nan), where=local_count > 0)
    return {'amplitude_deg': amplitude, 'boundary_local_amplitude_deg': local,
            'same_two_eyes': both, 'left_amplitude_deg': left, 'right_amplitude_deg': right}


def rebecca_events(root, out, cfg, track, prior):
    import pyarrow.parquet as pq

    from ip8.analysis.gaze_pupil_stage_a import link_recognition
    from ip8.analysis.rebecca_rq3_prepare import FIELDS
    from ip8.analysis.rebecca_rq3_phase35 import stream_recordings
    from ip8.studies import Study

    study = Study(root, 'rebecca')
    track(study.manifest_path)
    track(study.config_path)
    age_cfg = load_json(prior(cfg['rebecca_age'], 'protocol.json'))
    episodes = pd.read_parquet(prior(age_cfg['prepared'], 'route_features.parquet'))
    if len(episodes) != 472 or episodes.duplicated(['segment_id','policy']).any():
        raise ValueError('Incomplete frozen Rebecca route registry')
    source = study.base / study.config['references'][0]
    seal = study.base / 'reports/phase_c/protocol.json'
    track(seal)
    if track(source) != load_json(seal)['tsv_sha256']:
        raise ValueError('Rebecca TSV does not match the exact aligned reference')
    cols = [f'EyePos{eye}{axis} (ADCSmm)' for eye in ('Left','Right') for axis in 'XYZ']
    recordings = {record.recording_id: record for record in study.recordings()}
    by_alias = dict(tuple(episodes.groupby('recording_alias')))
    all_pairs, stats, files = [], [], []
    held_controls = []
    for key, export in stream_recordings(source, study, track, ['SaccadeIndex', *cols]):
        record = recordings[key]
        if track(record.parquet) != record.metadata['output_sha256']:
            raise ValueError('Rebecca gaze file does not match the release')
        table = pq.read_table(record.parquet, columns=[*FIELDS, 'eye_tracker_timestamp_us', 'native_unmapped_bytes_32_55'])
        data = {field: table[field].combine_chunks().to_numpy() for field in FIELDS}
        clock = table['eye_tracker_timestamp_us'].combine_chunks().to_numpy()
        if (not np.array_equal(clock, pd.to_numeric(export.EyeTrackerTimestamp).to_numpy()) or
                not np.array_equal(np.arange(1, len(clock)+1), pd.to_numeric(export.GazePointIndex).to_numpy())):
            raise ValueError('Historical event clock/index mismatch')
        raw = table['native_unmapped_bytes_32_55'].combine_chunks().buffers()[1]
        eyes = np.frombuffer(raw, dtype='<f4').reshape(-1, 2, 3).astype(float)
        reference = export[cols].apply(lambda column: pd.to_numeric(column.str.replace(',', '.', regex=False)))
        reference = reference.to_numpy().reshape(-1, 2, 3)
        ok = np.isfinite(reference)
        error = np.abs(eyes[ok] - reference[ok])
        if len(error) and np.quantile(error, .99) > .02:
            raise ValueError('Reference/native Rebecca eye geometry does not match at export precision')
        pairs, audit = rebecca_triplets(export, clock)
        files.append({'recording_alias': record.alias, 'gaze_samples': len(clock), **audit,
                      'eye_position_cells_compared': int(ok.sum()), 'eye_position_max_error_mm': float(error.max()) if len(error) else None,
                      'eye_position_p99_error_mm': float(np.quantile(error,.99)) if len(error) else None})
        for policy, cfg_policy in cfg['policies'].items():
            geometry = rebecca_vectors(data, eyes, pairs, cfg_policy['max_validity'], record.geometry, clock, cfg['pair_coverage'])
            events = pairs.assign(**geometry)
            for row in by_alias[record.alias].query('policy == @policy').itertuples():
                start, stop = int(row.sample_start_index), int(row.sample_stop_index_exclusive)
                found = events[events.lo.ge(start) & events.hi.le(stop)].copy()
                usable = found[found.amplitude_deg.notna()].copy()
                minimum = cfg['pair_coverage']['minimum_episode_pairs']
                usable['bin'] = np.clip(((data['recording_time_us'][usable.lo.to_numpy(int)] - row.start_us) * 10
                                          / (row.stop_us - row.start_us)).astype(int) + 1, 1, 10)
                pair_counts = usable.bin.value_counts().reindex(range(1,11), fill_value=0)
                summary = {'episode': row.segment_id, 'policy': policy, 'person_alias': row.study_alias,
                           'age_years': row.age_years, 'condition': row.condition_code, 'route': row.route_number,
                           'block': row.block_number, 'jrd_mean_deg': row.jrd_mean_deg, 'gaze_eligible': bool(row.eligible),
                           'gaze_support': row.overall_support_fraction, 'complete_geometry_pairs': len(usable),
                           'contained_timing_verified_pairs': len(found), 'minimum_pairs_per_bin': int(pair_counts.min()),
                           'median_amplitude_deg': usable.amplitude_deg.median(),
                           'mean_amplitude_deg': usable.amplitude_deg.mean(),
                           'mean_paired_fixation_duration_ms': usable.duration_ms.mean(),
                           'median_boundary_local_amplitude_deg': usable.boundary_local_amplitude_deg.median(),
                           'median_binocular_amplitude_deg': usable.loc[usable.same_two_eyes,'amplitude_deg'].median(),
                           'binocular_pairs': int(usable.same_two_eyes.sum()),
                           'amplitude_eligible': bool(row.eligible and len(usable) >= minimum),
                           'temporal_eligible': bool(row.eligible and len(usable) >= minimum and
                                                     pair_counts.min() >= cfg['pair_coverage']['minimum_per_temporal_bin'])}
                stats.append(summary)
                all_pairs.append(usable[['duration_ms','saccade_duration_ms','saccade_index','amplitude_deg',
                                         'boundary_local_amplitude_deg','same_two_eyes','bin','lo','hi']].assign(
                                         episode=row.segment_id,person_alias=row.study_alias,policy=policy, split='within_study'))
                if row.eligible and len(usable) >= minimum:
                    delta = summary['median_boundary_local_amplitude_deg'] - summary['median_amplitude_deg']
                    held_controls.append({'episode': row.segment_id, 'policy': policy, 'median_difference_deg': abs(delta),
                                          'relative_difference': abs(delta) / max(summary['median_amplitude_deg'], 1e-9)})
        if len(files) % 20 == 0:
            print(f'Rebecca saccade sequences audited: {len(files)}/59 recordings', flush=True)
    if len(files) != 59 or sum(r['gaze_samples'] for r in files) != 7_058_052 or len(stats) != 472:
        raise ValueError('Rebecca event audit is incomplete')
    frame = pd.concat(all_pairs, ignore_index=True)
    routes = pd.DataFrame(stats)
    routes['age_per_5_years'] = (routes.age_years - age_cfg['age_center_years']) / age_cfg['age_step_years']
    routes = link_recognition(root, cfg, routes, track, prior)
    if not routes.recognition_trials.eq(16).all():
        raise ValueError('Rebecca event features lack verified recognition outcomes')
    controls = pd.DataFrame(held_controls)
    c = cfg['rebecca_centroid_gate']
    controls['within_tolerance'] = (controls.median_difference_deg <= c['max_episode_median_difference_deg']) | (
        controls.relative_difference <= c['max_episode_relative_difference'])
    stability = controls.groupby('policy').within_tolerance.mean().to_dict()
    passed = all(v >= c['minimum_stable_episode_fraction'] for v in stability.values())
    save_table(out, 'rebecca_recording_event_audit', pd.DataFrame(files))
    save_table(out, 'rebecca_event_episodes', routes)
    save_table(out, 'rebecca_centroid_boundary_sensitivity', controls)
    k_diagnostic = {}
    if passed:
        k_pairs = stage_a_k(frame, out, 'rebecca_candidate_k', cfg['pair_coverage']['minimum_per_temporal_bin'],
                            cfg['pair_coverage']['minimum_episode_pairs'], discovery_only=False)
        bins = pd.read_parquet(out / 'rebecca_candidate_k_bins.parquet')
        eligible_bins = bins.merge(routes[['episode','policy','temporal_eligible']], on=['episode','policy'],
                                   validate='many_to_one').query('temporal_eligible')
        pass_limit = cfg['rebecca_k_shape_gate']['max_bin_mean_difference_z']
        k_diagnostic = (eligible_bins.assign(within_difference=(eligible_bins.k_fixed - eligible_bins.k_boundary_local)
                                             .abs().le(pass_limit)).groupby('policy').within_difference.mean().to_dict())
        eligible_routes = pd.read_parquet(out / 'rebecca_candidate_k_pairs.parquet').groupby(['episode','policy']).agg(
            mean_k=('k_fixed_pilot_reference','mean'), mean_boundary_local_k=('k_boundary_local_reference','mean')).reset_index()
        k_ready = routes.merge(eligible_routes, on=['episode','policy'], how='left', validate='one_to_one')
        save_table(out, 'rebecca_candidate_k_episodes', k_ready)
    else:
        save_table(out, 'rebecca_candidate_pairs', frame)
        k_pairs = 0
    plt, save = setup(out)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True)
    for ax, (policy, f) in zip(axes, routes.groupby('policy', sort=False)):
        x, y = f.median_amplitude_deg, f.median_boundary_local_amplitude_deg
        ax.scatter(x, y, c=np.where(f.amplitude_eligible, '#28658a', '#bebebe'), s=14, alpha=.65)
        ax.axline((0, 0), slope=1, color='#777777', ls='--')
        ax.set(title=policy, xlabel='Full-fixation centroids (degrees)', ylabel='Boundary-local centroids (degrees)')
    save(fig, '01_rebecca_centroid_sensitivity')
    return {'recordings': len(files), 'episode_policy_rows': len(routes), 'candidate_pairs_both_policies': len(frame),
            'stable_episode_fraction': stability, 'centroid_gate_passed': passed, 'candidate_k_pairs': k_pairs,
            'K_bin_stability_fraction': k_diagnostic,
            'exploratory_K_shape_gate_passed': bool(k_diagnostic) and all(v >= cfg['rebecca_k_shape_gate']['minimum_stable_bin_fraction']
                                                                        for v in k_diagnostic.values()),
            'physiological_endpoint_amplitude_admitted': False,
            'amplitude_eligible_episodes': {p:int(n) for p,n in routes.groupby('policy').amplitude_eligible.sum().items()},
            'temporal_eligible_episodes': {p:int(n) for p,n in routes.groupby('policy').temporal_eligible.sum().items()}}
