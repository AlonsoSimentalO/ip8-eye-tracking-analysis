"""Measure raw pupil diameter and outcome-blind support on linked learning episodes."""

import subprocess

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter

from ip8.analysis.event_gate_report import records
from ip8.analysis.rebecca_rq3_phase3 import save_table
from ip8.features.episodes import learning_arrays
from ip8.features.spatial import fuse, support_weights
from ip8.io.tables import load_json
from ip8.studies import Study
from ip8.visualization.phase4 import setup


PUPIL = ['pupil_left_mm', 'pupil_right_mm']


def weighted_median(values, weights):
    supported = np.isfinite(values) & (weights > 0)
    x, w = values[supported], weights[supported]
    if not len(x):
        return np.nan
    order = np.argsort(x, kind='stable')
    return float(x[order][np.searchsorted(np.cumsum(w[order]), w.sum() / 2)])


def brightness_sources(root, cfg, track):
    directory = root / cfg['ismini_imagery']
    link_path = directory / 'all_movie_interval_linkage.parquet'
    probes = directory / 'movie_probes.parquet'
    track(link_path)
    track(probes)
    links = pd.read_parquet(link_path)
    links = links[links.stimulus.str.fullmatch(r'P[12][AMR]\.avi', na=False)].set_index('media_interval_id')
    durations = pd.read_parquet(probes).set_index('file').source_duration_s
    assets = links[['stimulus', 'FileName', 'media_x_px', 'media_y_px']].drop_duplicates()
    if len(assets) != 6 or not links.movie_start_us.eq(0).all():
        raise ValueError('Missing source viewport or nonzero movie start')
    srgb = np.arange(256) / 255
    linear = np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055)**2.4)
    out = {}
    for row in assets.itertuples():
        file = root / 'Ismini/data/ismini_original_data/Movies' / row.FileName
        track(file)
        x, y = int(-row.media_x_px), int(-row.media_y_px)
        if (x, y) != (320, 180):
            raise ValueError('Unexpected Ismini viewport')
        source = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(file), '-an', '-vf',
                                          f'fps=2:start_time=0,crop=1280:720:{x}:{y},scale=160:90',
                                          '-threads', '1', '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1'])
        rgb = np.frombuffer(source, dtype=np.uint8).reshape(-1, 90, 160, 3)
        frame = linear[rgb] @ np.array([.2126, .7152, .0722])
        # One fixed screen-space aperture as a proxy for local image intensity.
        local = uniform_filter(frame, size=(1, 9, 9), mode='nearest')
        out[row.stimulus.removesuffix('.avi')] = (int(round(durations[row.FileName] * 1e6)), frame.mean(axis=(1, 2)), local)
    return out


def metrics(episode, data, geometry, cfg, gap, brightness):
    t = data['recording_time_us']
    lo = int(episode['start_us'])
    hi = int(episode['stop_us'])
    weights, period = support_weights(t, lo, hi, gap)
    if brightness is not None:
        movie_duration, frame_mean, local_images = brightness
        hi = min(hi, lo + movie_duration)
        weights = np.clip(np.minimum(weights, hi - t), 0, None)
    pc = np.column_stack([data[k] for k in PUPIL]).astype(float)
    codes = np.column_stack([data['validity_left'], data['validity_right']])
    context = {key: episode[key] for key in ['media_interval_id', 'person_alias', 'condition', 'route', 'age_group', 'age_years']}
    episode_rows, bins = [], []
    duration = hi - lo
    edges = np.linspace(lo, hi, cfg['temporal_bins'] + 1)
    for policy, rule in cfg['policies'].items():
        supported_by_eye = (codes <= rule['max_validity']) & np.isfinite(pc) & (pc > 0)
        count = supported_by_eye.sum(axis=1)
        supported = count > 0
        fused = np.divide(np.where(supported_by_eye, pc, 0).sum(axis=1), count,
                          out=np.full(len(count), np.nan), where=supported)
        both = count == 2
        plausible = (pc >= 1) & (pc <= 10)
        plausible_count = (plausible & supported_by_eye).sum(axis=1)
        fused_plausible = np.divide(np.where(plausible & supported_by_eye, pc, 0).sum(axis=1), plausible_count,
                                   out=np.full(len(count), np.nan), where=plausible_count > 0)
        support = weights[supported].sum() / duration
        contig = np.diff(t) <= gap
        reacquired = (supported[1:] != supported[:-1]) | ~contig
        # Transparent blink/reacquisition sensitivity, with samples retained in the main view.
        boundaries = t[1:][reacquired]
        near = np.zeros(len(t), bool)
        if len(boundaries):
            near = np.searchsorted(boundaries, t + 50_000, side='right') > np.searchsorted(boundaries, t - 50_000)
        per_bin = []
        xy, _, onscreen, _, _ = fuse(data, geometry, rule['max_validity'])
        if brightness is not None:
            frame_index = np.clip(np.floor((t - lo) / 500_000).astype(int), 0, len(frame_mean) - 1)
            history_index = np.maximum(frame_index - 1, 0)
            current, lagged = frame_mean[frame_index], frame_mean[history_index]
            local_brightness = np.full(len(t), np.nan)
            good = onscreen & supported
            u = np.minimum((xy[good, 0] * 160).astype(int), 159)
            v = np.minimum((xy[good, 1] * 90).astype(int), 89)
            local_brightness[good] = local_images[frame_index[good], v, u]
        for bin_number, (a, b) in enumerate(zip(edges[:-1], edges[1:]), 1):
            w = np.maximum(0, np.minimum(t + weights, b) - np.maximum(t, a))
            value = w[supported].sum() / (b - a)
            per_bin.append(value)
            bin_data = {**context, 'policy': policy, 'bin': bin_number, 'support': value,
                        'median_pupil_mm': weighted_median(fused, w),
                        'median_binocular_pupil_mm': weighted_median(np.where(both, fused, np.nan), w),
                        'eligible_bin_support': bool(value >= rule['each_bin'])}
            if brightness is not None:
                centers = (np.arange(len(frame_mean)) + .5) * .5 * 1e6 + lo
                frames_in_bin = (centers >= a) & (centers < b)
                f = np.flatnonzero(frames_in_bin)
                bin_data['frame_brightness_mean'] = float(np.mean(frame_mean[f])) if len(f) else np.nan
                bin_data['frame_brightness_lag_500ms_mean'] = float(np.mean(frame_mean[np.maximum(f-1, 0)])) if len(f) else np.nan
                use_local = good & (w > 0)
                bin_data['gaze_local_brightness_mean'] = float(np.average(local_brightness[use_local], weights=w[use_local])) if use_local.any() else np.nan
                bin_data['gaze_local_brightness_supported_seconds'] = float(w[use_local].sum() / 1e6)
            bins.append(bin_data)
        if abs(np.mean(per_bin) - support) > 1e-10:
            raise ValueError('Pupil time bins do not reconcile with route support')
        eligible = bool(support >= rule['overall'] and min(per_bin) >= rule['each_bin'])
        views = dict(median_pupil_mm=weighted_median(fused, weights),
                     median_left_mm=weighted_median(np.where(supported_by_eye[:, 0], pc[:, 0], np.nan), weights),
                     median_right_mm=weighted_median(np.where(supported_by_eye[:, 1], pc[:, 1], np.nan), weights),
                     median_binocular_pupil_mm=weighted_median(np.where(both, fused, np.nan), weights),
                     median_1_to_10_mm_sensitivity=weighted_median(fused_plausible, weights),
                     median_trim_near_losses_mm=weighted_median(np.where(~near, fused, np.nan), weights))
        episode_rows.append({**context, 'policy': policy, **views, 'pupil_support': support,
                             'left_support': weights[supported_by_eye[:, 0]].sum() / duration,
                             'right_support': weights[supported_by_eye[:, 1]].sum() / duration,
                             'binocular_support': weights[both].sum() / duration,
                             'minimum_bin_support': min(per_bin), 'support_after_loss_trim': weights[supported & ~near].sum() / duration,
                             'raw_values_outside_1_10_in_usable_eyes': int((supported_by_eye & ~plausible & (weights[:, None] > 0)).sum()),
                             'native_period_us': period, 'pupil_eligible': eligible,
                             'eligible_reason': 'eligible' if eligible else 'whole_episode_support' if support < rule['overall'] else 'temporal_bin_support'})
        if brightness is not None and (weights > 0).any():
            episode_rows[-1].update(frame_brightness_weighted_mean=float(np.average(current, weights=weights)),
                                    frame_brightness_lag_500ms_weighted_mean=float(np.average(lagged, weights=weights)))
    return episode_rows, bins


def prepare_registry(root, cfg, prior, name, study):
    if name == 'ismini':
        data = pd.read_parquet(prior(cfg['ismini_prepared'], 'learning_episodes.parquet')).query('policy == "Strict"')
        cols = ['media_interval_id', 'samples']
        registry = pd.read_parquet(prior(cfg['ismini_native_registry'], 'Strict/episode_registry.parquet'), columns=cols)
        data = data.merge(registry, on='media_interval_id', validate='one_to_one')
        data['age_years'] = data['exact_age_years']
        return data, 5000, ['media_interval_id', 'turn_recall', 'phase', 'observed_block_position', 'stimulus', 'MRT40', 'VSM24']
    age = load_json(prior(cfg['rebecca_age'], 'protocol.json'))
    data = pd.read_parquet(prior(age['prepared'], 'route_features.parquet')).query('policy == "Strict"').copy()
    ids = {record.alias: record.recording_id for record in study.recordings()}
    data['recording_id'] = data.recording_alias.map(ids)
    data = data.rename(columns={'segment_id': 'media_interval_id', 'study_alias': 'person_alias',
                                'route_number': 'route', 'condition_code': 'condition'})
    data['age_group'] = None
    data['age_per_5_years'] = (data.age_years - age['age_center_years']) / age['age_step_years']
    return data, 25000, ['media_interval_id', 'jrd_mean_deg', 'block_number', 'age_per_5_years']


def link_recognition(root, cfg, frame, track, prior):
    release = load_json(prior(cfg['rebecca_recognition'], 'sources.json'))
    path = root / cfg['rebecca_quality'] / 'behaviour_person_route.csv'
    if track(path) != release[path.relative_to(root).as_posix()]:
        raise ValueError('Recognition score source differs from its verified release')
    keys = ['person_alias', 'route', 'condition']
    cols = ['recognition_trials', 'recognition_correct', 'recognition_missing', 'original_trials',
            'original_correct', 'foil_trials', 'foil_correct']
    scores = pd.read_csv(path).rename(columns={'study_alias': 'person_alias', 'route_number': 'route', 'condition_code': 'condition'})
    return frame.merge(scores[keys + cols], on=keys, how='left', validate='many_to_one')


def measure_pupils(root, out, cfg, track, prior):
    image = brightness_sources(root, cfg, track)
    summaries = {}
    all_coverage = []
    for name, count in [('ismini', 483), ('rebecca', 236)]:
        study = Study(root, name)
        track(study.manifest_path)
        registry, gap, outcomes = prepare_registry(root, cfg, prior, name, study)
        if len(registry) != count or registry.media_interval_id.duplicated().any() or registry.recording_id.isna().any():
            raise ValueError('Incomplete learning registry for pupil extraction')
        values, bins = [], []
        for i, (episode, recording, data) in enumerate(learning_arrays(study, records(registry), track, PUPIL), 1):
            frame = image[episode['stimulus']] if name == 'ismini' else None
            v, b = metrics(episode, data, recording.geometry, cfg, gap, frame)
            values.extend(v)
            bins.extend(b)
            if i % 100 == 0:
                print(f'Pupil extraction {name}: {i}/{count} learning episodes', flush=True)
        rows, chunks = pd.DataFrame(values), pd.DataFrame(bins)
        if len(rows) != 2 * count or len(chunks) != 20 * count:
            raise ValueError('Pupil extraction did not retain every route and policy')
        linked = rows.merge(registry[outcomes], on='media_interval_id', validate='many_to_one')
        if name == 'rebecca':
            linked = link_recognition(root, cfg, linked, track, prior)
            assert linked.recognition_trials.eq(16).all() and linked.age_years.notna().all()
        else:
            assert linked.turn_recall.between(0, 7).all()
        for filename, frame in [('pupil_episodes', linked), ('pupil_bins', chunks)]:
            save_table(out, f'{name}_{filename}', frame)
        coverage = linked.groupby(['policy', 'condition', 'age_group'], dropna=False).agg(
            episode_count=('pupil_eligible', 'size'), eligible_episodes=('pupil_eligible', 'sum'),
            median_support=('pupil_support', 'median'), median_binocular_support=('binocular_support', 'median')).reset_index()
        all_coverage.append(coverage.assign(study=name))
        eligible = linked[linked.pupil_eligible]
        summaries[name] = {policy: {'episodes': len(sub), 'people': sub.person_alias.nunique(),
            'median_binocular_sensitivity_abs_mm': float((sub.median_pupil_mm-sub.median_binocular_pupil_mm).abs().median()),
            'median_loss_trim_sensitivity_abs_mm': float((sub.median_pupil_mm-sub.median_trim_near_losses_mm).abs().median())}
            for policy, sub in eligible.groupby('policy')}
        if name == 'ismini':
            observed = chunks.query('policy == "Strict"').merge(registry[['media_interval_id','stimulus']], on='media_interval_id')
            brightness = observed.groupby(['stimulus','bin']).frame_brightness_mean.first().reset_index()
            save_table(out, 'ismini_nominal_frame_brightness_by_stimulus_bin', brightness)
    coverage = pd.concat(all_coverage, ignore_index=True)
    save_table(out, 'pupil_coverage', coverage)
    plt, save = setup(out)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, name in zip(axes, ['ismini', 'rebecca']):
        sample = coverage[coverage.study.eq(name)].copy()
        labels = sample.condition.astype(str) if name == 'rebecca' else sample.condition + ' / ' + sample.age_group
        sample['group'] = labels
        for index, (policy, group) in enumerate(sample.groupby('policy', sort=False)):
            group = group.sort_values('group')
            ax.bar(np.arange(len(group)) + (index-.5)*.36, 100*group.eligible_episodes/group.episode_count, width=.36, label=policy)
        ax.set_xticks(range(len(group)), group.group, rotation=35, ha='right')
        ax.set(title=name.capitalize(), ylabel='Pupil-eligible episodes (%)', ylim=(0,105))
        ax.legend(fontsize=8)
    save(fig, '01_pupil_episode_eligibility')
    return {'pupil_episode_coverage': summaries, 'pupil_diameter_candidate_admitted': True,
            'task_evoked_pupil_cognitive_interpretation_admitted': False,
            'ismini_frame_and_gaze_local_brightness_proxy': True, 'rebecca_brightness_available': False}
