"""Existing-result synthesis and fully traced illustrative recordings, without fits."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import importlib.metadata
import json
import subprocess
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from ip8.io.tables import load_json, write_json, sqlite_readonly
from ip8.provenance.store import fingerprint, sha256
from ip8.surveys.sources import file_guard, verify_guard
from ip8.analysis.preparation import write_table
from ip8.analysis.event_gate_report import records
from ip8.studies import Study
from ip8.features.episodes import learning_arrays
from ip8.features.spatial import fuse, support_weights, spatial_values
from ip8.validation.metric_examples import select_triplets, payload, movie_to_screen


def read_tables(root, out, cfg, track):
    registries = {}
    tables = {n: [] for n in ['coefficients', 'contrasts', 'model_diagnostics', 'primary_cluster_OLS',
                              'primary_influence', 'model_coverage']}
    family_features = [('global_models', cfg['features'][:2]), ('temporal_models', [cfg['features'][2]]),
                       ('fixation_models', [cfg['features'][3]])]
    coverage = []
    for version in cfg['versions']:
        reg = None
        for source_key, features in family_features:
            folder = root/cfg[source_key]/version
            for name in tables:
                path = folder/(name+'.parquet')
                track(path)
                d = pd.read_parquet(path)
                d['version'] = version
                d['source_run'] = cfg[source_key]
                tables[name].append(d)
            path = folder/'episode_registry.parquet'
            track(path)
            current = pd.read_parquet(path)
            if len(current) != 483 or current.media_interval_id.nunique() != 483:
                raise ValueError('Full registry scope changed')
            for feature in features:
                elig = current[current.eligible]
                for (age, style), group in current.groupby(['age_group', 'condition']):
                    ok = group[group.eligible]
                    coverage.append({'version': version, 'feature': feature, 'age_group': age, 'condition': style,
                                     'captured_episodes': len(group), 'eligible_episodes': len(ok),
                                     'eligible_people': ok.person_alias.nunique()})
                coverage.append({'version': version, 'feature': feature, 'age_group': 'All', 'condition': 'All',
                                 'captured_episodes': len(current), 'eligible_episodes': len(elig),
                                 'eligible_people': elig.person_alias.nunique()})
            if reg is None:
                reg = current.copy()
                reg['global_eligible'] = reg.eligible
                reg = reg.drop(columns='eligible')
            else:
                prefix = 'temporal' if source_key == 'temporal_models' else 'fixation'
                wanted = ['media_interval_id', *features, 'eligible']
                if prefix == 'fixation':
                    wanted += ['complete_fixation_events', 'censored_fraction', 'all_fixation_events']
                reg = reg.merge(current[wanted].rename(columns={'eligible': prefix+'_eligible'}),
                                on='media_interval_id', validate='one_to_one')
        reg['all_four_eligible'] = reg.global_eligible & reg.temporal_eligible & reg.fixation_eligible
        registries[version] = reg
        write_table(out/version/'all_episode_metric_registry', records(reg))
    combined = {k: pd.concat(v, ignore_index=True) for k, v in tables.items()}
    for key, d in combined.items():
        write_table(out/'synthesis'/('all_'+key), records(d))
    write_table(out/'synthesis/coverage', records(pd.DataFrame(coverage)))
    primary = combined['coefficients'].query("model == 'M3_quality'").copy()
    write_table(out/'synthesis/primary_estimates', records(primary))
    target = combined['coefficients']
    target = target[target.term.isin(['Older', 'MRT_z', 'VSM_z']) | target.term.str.startswith('Older_x_')].copy()
    target['interval_excludes_zero'] = (target.lower_95 > 0) | (target.upper_95 < 0)
    target['cognitive_interpretation_qualified'] = target.model != 'S_raw_M3'
    write_table(out/'synthesis/age_ability_all_specifications', records(target))
    return registries, combined, pd.DataFrame(coverage)


def imagery(root, out, cfg, selected, track):
    base = root/cfg['original_project']
    inventory = []
    for folder in ['Movies', 'Instructions', 'WebImages']:
        files = list((base/folder).iterdir())
        inventory.append({'folder': folder, 'files': sum(p.is_file() for p in files),
                          'bytes': sum(p.stat().st_size for p in files if p.is_file()),
                          'interpretation': 'authored dynamic route stimuli' if folder == 'Movies' else
                          'instructions; not route-learning imagery' if folder == 'Instructions' else
                          'archived browser pages; not assumed synchronized route-video frames'})
    write_table(out/'imagery/source_inventory', inventory)
    dbpath = base/'database.db3'
    track(dbpath)
    with sqlite_readonly(dbpath) as db:
        rows = pd.read_sql_query('SELECT ms.MediaSeqId AS media_interval_id, ms.MediaId, ms.RecordingId, '
            'ms.Start AS db_start, ms.Stop AS db_stop, ms.StreamStart, ms.StreamEnd, '
            'r.TestId, r.ParticipantId AS db_participant_id, '
            'mv.X, mv.Y, mv.Width, mv.Height, mv.Start AS movie_start_us, mv.Stop AS movie_stop_us, '
            'm.Name AS media_name, m.FileId, f.FileName, f.FileSize '
            'FROM MediaSeq ms JOIN MovieSeq mv ON ms.MediaSeqId=mv.MediaSeqId '
            'JOIN Media m ON ms.MediaId=m.MediaId JOIN File f ON m.FileId=f.FileId '
            'JOIN Recording r ON ms.RecordingId=r.RecordingId', db)
    track(root/'Ismini/derived/tgd_core/v0.1/media_intervals.parquet')
    intervals = pd.read_parquet(root/'Ismini/derived/tgd_core/v0.1/media_intervals.parquet')
    linked = rows.merge(intervals, on='media_interval_id', validate='one_to_one')
    linked['envelope_minus_media_duration_ms'] = ((linked.db_stop-linked.db_start) -
                                               (linked.movie_stop_us-linked.movie_start_us))/1000
    linked['route_stimulus_asset'] = linked.stimulus.str.replace('.avi', '', regex=False).isin(['P1A', 'P1M', 'P1R', 'P2A', 'P2M', 'P2R'])
    linked['asset_present_in_Movies'] = linked.FileName.map(lambda name: (base/'Movies'/name).is_file())
    write_table(out/'imagery/all_movie_interval_linkage', records(linked))
    probes, probe_rows = {}, []
    tools = load_json(root/'configs/tools.local.json')
    track(root/'configs/tools.local.json')
    ffprobe = tools['ffprobe']
    ffmpeg = str(Path(ffprobe).with_name('ffmpeg.exe'))
    for name in sorted(linked.loc[linked.route_stimulus_asset, 'FileName'].unique()):
        path = base/'Movies'/name
        track(path)
        result = subprocess.run([ffprobe, '-v', 'error', '-show_streams', '-show_format', '-of', 'json', str(path)],
                                check=True, capture_output=True, text=True)
        probe = json.loads(result.stdout)
        stream = next(s for s in probe['streams'] if s['codec_type'] == 'video')
        row = {'file': name, 'source_width': stream['width'], 'source_height': stream['height'],
               'source_duration_s': float(stream['duration']), 'fps': stream['avg_frame_rate'],
               'frames': int(stream['nb_frames']), 'codec': stream['codec_name']}
        probes[name] = row
        probe_rows.append(row)
    write_table(out/'imagery/movie_probes', probe_rows)
    (out/'imagery/frames').mkdir(parents=True)
    study = Study(root, 'ismini')
    recording_objects = {r.recording_id: r for r in study.recordings()}
    contexts = {}
    links = []
    for episode in selected.to_dict('records'):
        source = linked[linked.media_interval_id == episode['media_interval_id']]
        if len(source) != 1:
            raise ValueError('Example does not have unique native movie linkage')
        row = source.iloc[0].to_dict()
        if row['RecordingId'] != episode['recording_id'] or row['media_name'] != episode['stimulus']+'.avi':
            raise ValueError('Recording or stimulus/movie identity mismatch')
        if row['start_us'] != episode['start_us'] or row['stop_us'] != episode['stop_us']:
            raise ValueError('Interval clocks differ from frozen episode')
        probe = probes[row['FileName']]
        record = recording_objects[episode['recording_id']]
        geometry = record.geometry
        if row['db_participant_id'] != episode['native_participant_id']:
            raise ValueError('Native participant linkage differs from frozen registry')
        for native, sidecar in [('X', 'media_x_px'), ('Y', 'media_y_px'), ('Width', 'media_width_px'), ('Height', 'media_height_px')]:
            if row[native] != row[sidecar]:
                raise ValueError('Native display transform differs from frozen interval')
        if row['Width'] != probe['source_width'] or row['Height'] != probe['source_height']:
            raise ValueError('A scaled media transform needs an explicit adapter')
        x, y = -int(row['X']), -int(row['Y'])
        w, h = int(geometry['display_width_px']), int(geometry['display_height_px'])
        if not (0 <= x <= probe['source_width']-w and 0 <= y <= probe['source_height']-h):
            raise ValueError('Metadata viewport is not contained in movie')
        p = movie_to_screen(np.array([[x, y], [x+w, y+h]]), {**row, **probe}, geometry)
        if not np.allclose(p, [[0, 0], [1, 1]], atol=1e-12):
            raise ValueError('Movie/screen corner transform failed')
        n = probe['frames']//2
        frame = out/'imagery/frames'/(episode['stimulus']+'_source_middle.png')
        if not frame.exists():
            subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-i', str(base/'Movies'/row['FileName']),
                            '-vf', 'select=eq(n\\,'+str(n)+')', '-frames:v', '1', '-vsync', '0', str(frame)],
                           check=True, capture_output=True)
        with Image.open(frame) as im:
            if im.size != (probe['source_width'], probe['source_height']):
                raise ValueError('Extracted frame dimensions disagree with probe')
            cropped = np.asarray(im.convert('RGB').crop((x, y, x+w, y+h))).copy()
        links.append({**{k: episode[k] for k in ['person_alias', 'age_group', 'condition', 'route', 'phase',
                                               'media_interval_id', 'recording_id', 'stimulus']},
                      **row, **probe, 'native_tgd_path': record.native.relative_to(root).as_posix(),
                      'parquet_path': record.parquet.relative_to(root).as_posix(),
                      'context_frame_index_zero_based': n,
                      'context_source_time_s': n/float(eval_fraction(probe['fps'])),
                      'viewport_width_px': w, 'viewport_height_px': h, 'crop_left_px': x, 'crop_top_px': y,
                      'image_identity_and_geometry_verified': True,
                      'frame_display_synchronization_verified': False, 'gaze_overlay_created': False})
        contexts[episode['media_interval_id']] = cropped
    write_table(out/'imagery/selected_image_correspondence', records(pd.DataFrame(links)))
    return contexts, links


def eval_fraction(value):
    a, b = value.split('/')
    return float(a)/float(b)


def run(root, out, cfgpath):
    root, out = Path(root), Path(out)
    cfg = load_json(cfgpath)
    guard = file_guard(root)
    write_json(out/'preservation_before.json', guard)
    inputs, seals = {}, {}

    def track(path):
        name = Path(path).relative_to(root).as_posix()
        if name not in inputs:
            inputs[name] = fingerprint(path)

    track(cfgpath)
    for key in ['phase4', 'global_models', 'temporal_models', 'fixation_models', 'fixation_audit']:
        folder = root/cfg[key]
        track(folder/'run.json')
        seal = load_json(folder/'run.json')
        if seal['status'] != 'complete' or not all(sha256(folder/n) == h for n, h in seal['outputs'].items()):
            raise ValueError('Frozen input seal failed: '+str(folder))
        seals[cfg[key]] = seal['outputs']
    # Read the dated interpretation and protocol evidence as well as numerical tables.
    supporting = ['docs/analysis/ismini_rq1_phase5.md', 'docs/analysis/ismini_rq1_phase5_temporal.md',
                  'docs/analysis/ismini_rq1_phase5_v3.md', 'docs/analysis/ismini_rq1_phase4.md',
                  'Ismini/reports/experimental_reconstruction/README.md',
                  'Ismini/reports/experimental_reconstruction/thesis_evidence.json',
                  'runs/2026-11-19_fixation_review_v1/validation.json',
                  'runs/2026-11-19_fixation_review_v1/reference_censoring_domain.json']
    for name in supporting:
        track(root/name)
    write_json(out/'protocol_before_selection.json', cfg)
    write_json(out/'environment.json', {'packages': {d.metadata['Name']: d.version for d in importlib.metadata.distributions()}})
    for version in cfg['versions']:
        (out/version).mkdir()
    (out/'synthesis').mkdir()
    (out/'imagery').mkdir()
    registries, combined, coverage = read_tables(root, out, cfg, track)
    chosen, ranks, pool = select_triplets(registries['Strict'], cfg['features'], cfg['example_route'])
    write_table(out/'selection/selected_episodes', records(chosen))
    write_table(out/'selection/candidate_person_triplets', records(ranks))
    write_table(out/'selection/eligible_episode_ranks', records(pool))
    contexts, links = imagery(root, out, cfg, chosen, track)
    path = root/cfg['temporal_models']/'bin_views_all.parquet'
    track(path)
    bins = pd.read_parquet(path)
    path = root/cfg['fixation_models']/'generation/events_all.parquet'
    track(path)
    all_events = pd.read_parquet(path)
    all_events = all_events[all_events.media_interval_id.isin(chosen.media_interval_id)]
    prepared, checks, samples, centroid_rows = {}, [], 0, []
    for episode, record, data in learning_arrays(Study(root, 'ismini'), chosen.to_dict('records'), track):
        key = episode['media_interval_id']
        t = data['recording_time_us']
        samples += len(t)
        weights, _ = support_weights(t, episode['start_us'], episode['stop_us'])
        for version, maxval in [('Strict', 0), ('Flexible', 1)]:
            frozen = registries[version].set_index('media_interval_id').loc[key].to_dict()
            xy, _, mask, _, _ = fuse(data, record.geometry, maxval)
            evs = all_events[(all_events.media_interval_id == key) & (all_events.version == version)].to_dict('records')
            item = payload(xy, mask, weights, evs, t)
            errors = {name: abs(item[name]-frozen[name]) for name in cfg['features'] if name != 'temporal_rms_change'}
            local = bins[(bins.media_interval_id == key) & (bins.version == version) & (bins.bins == 10)].sort_values('bin')
            edges = np.linspace(episode['start_us'], episode['stop_us'], 11)
            direct = []
            for a, b in zip(edges[:-1], edges[1:]):
                w = np.maximum(0, np.minimum(t+weights, b)-np.maximum(t, a))
                direct.append(spatial_values(xy, mask, w)['rms_spatial_dispersion'])
            temporal = float(np.mean(direct[-3:])-np.mean(direct[:3]))
            errors['temporal_rms_change'] = abs(temporal-frozen['temporal_rms_change'])
            errors['maximum_bin_reconstruction_error'] = float(np.max(np.abs(np.asarray(direct)-local.rms.to_numpy())))
            if max(errors.values()) > 1e-9 or abs(item['occupancy'].sum()-1) > 1e-12:
                raise ValueError('Illustration does not reproduce its frozen measurements')
            item.update(episode={**frozen, 'media_interval_id': key}, bins=local.to_dict('records'),
                        context=contexts[key], relative_t=(t-episode['start_us'])/1e6,
                        duration_s=(episode['stop_us']-episode['start_us'])/1e6)
            prepared[(key, version)] = item
            checks.append({'media_interval_id': key, 'version': version, 'samples': len(t),
                           'on_display_samples_used': int(mask.sum()), 'no_sample_subsampling': True, **errors})
            centroid_rows.extend({'media_interval_id': key, 'version': version, **row} for row in item['events'])
        print('Verified all four visual endpoints: '+episode['age_group']+' '+episode['condition']+' '+episode['person_alias'], flush=True)
    write_table(out/'visualization_numerical_checks', checks)
    write_table(out/'event_display_centroids', centroid_rows)
    from ip8.visualization.rq1_examples import figures, comparisons
    figures(out, cfg, chosen, prepared)
    comparisons(out, cfg, registries, combined, chosen, prepared, coverage)
    from ip8.analysis.rq1_consolidation_report import reports
    reports(out, cfg, chosen, ranks, registries, combined, coverage, links, samples)
    # Preserve the exact operational implementation/configuration for this new execution.
    with ZipFile(out/'execution_code_snapshot.zip', 'w', ZIP_DEFLATED) as z:
        for p in sorted((root/'code/ip8').rglob('*.py')):
            z.write(p, p.relative_to(root).as_posix())
        for name in ['configs/studies/ismini_rq1_consolidation.json', 'pyproject.toml', 'requirements-stats.lock']:
            z.write(root/name, name)
    intact = all(fingerprint(root/n) == value for n, value in inputs.items())
    protected = verify_guard(root, guard)
    previous = all(sha256(root/folder/n) == h for folder, outputs in seals.items() for n, h in outputs.items())
    strict = {p.relative_to(out/'Strict').as_posix() for p in (out/'Strict').rglob('*') if p.is_file()}
    flexible = {p.relative_to(out/'Flexible').as_posix() for p in (out/'Flexible').rglob('*') if p.is_file()}
    if strict != flexible:
        raise ValueError('Matched illustration deliverables differ')
    validation = {'passed': intact and protected['passed'] and previous,
                  'inputs_unchanged': intact, 'historical_preservation': protected, 'frozen_outputs_unchanged': previous,
                  'new_statistical_model_fits': 0, 'example_episodes': len(chosen), 'example_people': chosen.person_alias.nunique(),
                  'same_person_across_renderings_within_age': True, 'same_route_all_examples': cfg['example_route'],
                  'original_samples_in_six_examples': samples, 'all_example_samples_used_no_subsampling': True,
                  'maximum_endpoint_or_bin_error': max(max(r[k] for k in r if 'error' in k or k in cfg['features']) for r in checks),
                  'image_identity_geometry_verified': True, 'frame_synchronization_claimed': False,
                  'whole_episode_gaze_on_video_frame_overlays': False, 'Strict_Flexible_deliverables_match': True,
                  'other_RQs_started': False}
    write_json(out/'validation.json', validation)
    write_json(out/'source_manifest.json', inputs)
    if not validation['passed']:
        raise ValueError('Preservation verification failed')
    return validation
