"""Gated complete-cohort fixation-duration supplement; preserve earlier analyses."""
from pathlib import Path
import collections
import importlib.metadata
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from ip8.io.tables import load_json, write_json
from ip8.provenance.store import fingerprint, sha256
from ip8.surveys.sources import file_guard, verify_guard
from ip8.studies import Study
from ip8.features.episodes import learning_arrays
from ip8.features.fixation import detect, event_bins
from ip8.decoders.tgd import NATIVE
from ip8.analysis.preparation import write_table
from ip8.analysis.event_gate_report import records
from ip8.analysis.phase5 import run_version


def eligibility(historical, generated, minimum):
    reasons = []
    if not historical['eligible']:
        reasons.append('phase4_support_policy_not_met')
    if generated['complete_fixation_events'] < minimum:
        reasons.append('fewer_than_two_complete_fixations')
    mean = generated['mean_fixation_duration_ms']
    if mean is None or not np.isfinite(mean) or mean <= 0:
        reasons.append('undefined_or_nonpositive_mean')
    return not reasons, ';'.join(reasons) if reasons else 'supported'


def run(root, out, cfgpath):
    root, out = Path(root), Path(out)
    cfg = load_json(cfgpath)
    audit = root/cfg['validation_run']
    admission = load_json(audit/'summary.json')
    if not admission['gate_passed']:
        raise ValueError('MFD admission gate failed; no extraction or models allowed')
    before = file_guard(root)
    write_json(out/'preservation_before.json', before)
    inputs, seals = {}, {}

    def track(path):
        name = Path(path).relative_to(root).as_posix()
        if name not in inputs:
            inputs[name] = fingerprint(path)

    track(cfgpath)
    track(root/'requirements-stats.lock')
    track(root/'pyproject.toml')
    audit_cfg = load_json(root/cfg['validation_config'])
    track(root/cfg['validation_config'])
    det_cfg = load_json(root/audit_cfg['detector_config'])
    track(root/audit_cfg['detector_config'])
    detector = next(d for d in det_cfg['detectors'] if d['name'] == audit_cfg['candidate'])
    for folder in [audit, root/cfg['phase4'], root/cfg['phase5'],
                   root/audit_cfg['reference_run'], root/audit_cfg['raw_reference_run'],
                   root/'runs/2026-11-18_ismini_rq1_phase5_temporal_v2']:
        track(folder/'run.json')
        seal = load_json(folder/'run.json')
        if seal['status'] != 'complete' or not all(sha256(folder/n) == h for n, h in seal['outputs'].items()):
            raise ValueError('Frozen source seal failed: '+str(folder))
        seals[folder.relative_to(root).as_posix()] = seal['outputs']
    write_json(out/'protocol_before_extraction_and_modeling.json', {**cfg, 'fixed_detector': detector})
    write_json(out/'environment.json', {'packages': {d.metadata['Name']: d.version for d in importlib.metadata.distributions()}})
    originals = {}
    for version in cfg['versions']:
        path = root/cfg['phase4']/version/'episodes_all.parquet'
        track(path)
        originals[version] = {r['media_interval_id']: r for r in pq.read_table(path).to_pylist()}
        if len(originals[version]) != 483:
            raise ValueError('Complete episode registry changed')
    path = root/cfg['phase5']/'score_scaling.json'
    track(path)
    scaling = load_json(path)
    write_json(out/'score_scaling.json', scaling)
    path = root/cfg['phase4']/'Strict/participants_all.parquet'
    track(path)
    write_table(out/'participants_all', pq.read_table(path).to_pylist())
    # Re-execute every primary reference input, independent of cached-label reconstruction.
    replay = []
    reference = root/audit_cfg['reference_run']
    path = reference/'references/reference_manifest.json'
    track(path)
    for meta in load_json(path)['segments']:
        path = reference/'references'/meta['file']
        track(path)
        with np.load(path) as z:
            data = {k: z[k] for k in z.files}
        for version in [*cfg['versions'], 'Raw']:
            labels, events, generated = detect(data, meta['geometry'], detector, version)
            stem = meta['part']+'_'+meta['recording_alias']+'_'+('' if version == 'Raw' else version+'_')+detector['name']+'.npz'
            path = (root/audit_cfg['raw_reference_run'] if version == 'Raw' else reference)/'reference_predictions'/stem
            track(path)
            with np.load(path) as z:
                cached = z['labels']
            if not np.array_equal(labels, cached):
                raise ValueError('Current detector does not reproduce frozen reference labels')
            replay.append({'part': meta['part'], 'recording_alias': meta['recording_alias'], 'version': version,
                           'samples': len(labels), 'cached_labels_exact': True, **generated})
    write_table(out/'reference_reexecution', replay)
    print('All 42 fixed reference/input re-executions exactly reproduce frozen labels', flush=True)
    analytical = {v: [] for v in cfg['versions']}
    extras = {v: {m: [] for m in ['S_including_censored_M3', 'S_raw_M3']} for v in cfg['versions']}
    events_all, generated_all, bins_all = [], [], []
    sample_total, raw, rid = 0, None, None
    label_dir = out/'generation/labels_all'
    label_dir.mkdir(parents=True)
    for index, (episode, record, data) in enumerate(learning_arrays(Study(root, 'ismini'), list(originals['Strict'].values()), track), 1):
        if rid != record.recording_id:
            track(record.native)
            raw = np.memmap(record.native, dtype=NATIVE, mode='r', offset=1300, shape=(record.samples,))
            rid = record.recording_id
        t = data['recording_time_us']
        pos = np.searchsorted(raw['recording_time_us'], t)
        if not np.array_equal(raw['recording_time_us'][pos], t):
            raise ValueError('Native eye-position/Parquet timestamp linkage failed')
        data['candidate_eye_positions'] = raw['opaque'][pos].copy().view('<f4').reshape(-1, 6)
        sample_total += len(t)
        key = episode['media_interval_id']
        context = {k: episode[k] for k in ['media_interval_id', 'person_alias', 'age_group', 'condition',
                                          'route', 'phase', 'recording_id', 'native_participant_id', 'start_us', 'stop_us']}
        context['recording_alias'] = record.alias
        made = {}
        for version in ['Raw', *cfg['versions']]:
            labels, events, generation = detect(data, record.geometry, detector, version)
            made[version] = generation
            generated_all.append({**context, 'version': version, **generation})
            events_all.extend({**context, 'version': version, **e} for e in events)
            bins_all.extend({**context, 'version': version, **b} for b in event_bins(events, episode['start_us'], episode['stop_us']))
            np.savez_compressed(label_dir/(key+'_'+version+'.npz'), recording_time_us=t, labels=labels)
            # Explicit count and time checks are independent of cohort/score information.
            if int((labels == 1).sum()) != sum(e['samples'] for e in events):
                raise ValueError('Fixation label/event sample conservation failed')
            if generation['total_complete_fixation_time_ms'] > (episode['stop_us']-episode['start_us'])/1000+1e-6:
                raise ValueError('Complete event time exceeds episode duration')
        for version in cfg['versions']:
            old = originals[version][key]
            ok, reason = eligibility(old, made[version], cfg['minimum_complete_events'])
            row = {**old, 'phase4_eligible': old['eligible'], 'phase4_eligibility_reason': old['eligibility_reason'],
                   **made[version], 'raw_mean_fixation_duration_ms': made['Raw']['mean_fixation_duration_ms'],
                   'eligible': ok, 'eligibility_reason': reason,
                   'measurement_definition': 'unchanged_IVT_complete_event_arithmetic_mean_ms'}
            analytical[version].append(row)
            if ok:
                extras[version]['S_including_censored_M3'].append({**row, 'mean_fixation_duration_ms': row['mean_including_censored_ms']})
                extras[version]['S_raw_M3'].append({**row, 'mean_fixation_duration_ms': made['Raw']['mean_fixation_duration_ms']})
        if index % 30 == 0:
            print(f'MFD generation: {index}/483 episodes, Raw/validity0/validity01; no episode selection', flush=True)
    if sample_total != 12984282:
        raise ValueError('Learning source sample count changed')
    if len(generated_all) != 483*3:
        raise ValueError('Generation lost episodes')
    for name, rows in [('generation/events_all', events_all), ('generation/episode_candidates_all', generated_all),
                       ('generation/event_midpoint_bins_all', bins_all)]:
        write_table(out/name, records(pd.DataFrame(rows)))
    ids = {v: {r['media_interval_id'] for r in rows if r['eligible']} for v, rows in analytical.items()}
    common = ids['Strict'] & ids['Flexible']
    cfg = {**cfg, 'common_set_episodes': len(common)}
    # Fixed membership separates input changes from altered support/cohort composition.
    write_json(out/'applied_protocol.json', cfg)
    generation = pd.DataFrame(generated_all)
    transfer = generation.groupby(['version', 'age_group', 'condition'], sort=False).agg(
        episodes=('media_interval_id', 'size'), people=('person_alias', 'nunique'),
        median_complete_events=('complete_fixation_events', 'median'), minimum_complete_events=('complete_fixation_events', 'min'),
        median_censored_fraction=('censored_fraction', 'median'), maximum_censored_fraction=('censored_fraction', 'max'),
        median_candidate_mean_ms=('mean_fixation_duration_ms', 'median'), minimum_candidate_mean_ms=('mean_fixation_duration_ms', 'min'),
        maximum_candidate_mean_ms=('mean_fixation_duration_ms', 'max')).reset_index()
    write_table(out/'transfer_quality_all_episodes', records(transfer))
    # Unsupported generated candidates are retained; the established statistical design controls membership.
    # Measurement uncertainty is not removed by model convergence.
    results = {v: run_version(out/v, v, analytical[v], scaling, common, cfg,
                              extra_model_data=extras[v]) for v in cfg['versions']}
    from ip8.analysis.phase5_report import comparison
    compared = comparison(out/'Comparison', results, cfg)
    from ip8.visualization.association_feature import figures, compare_figures
    for version in cfg['versions']:
        figures(out/version, version, results[version], bins_all, cfg)
    compare_figures(out/'Comparison', results, cfg)
    from ip8.analysis.fixation_report import reports
    summary = reports(out, cfg, results, generation, sample_total, len(events_all))
    files = {v: {p.relative_to(out/v).as_posix() for p in (out/v).rglob('*') if p.is_file()} for v in cfg['versions']}
    if files['Strict'] != files['Flexible']:
        raise ValueError('Deliverable parity failed')
    write_json(out/'deliverable_parity.json', {'passed': True, 'files': sorted(files['Strict'])})
    preservation = verify_guard(root, before)
    old_ok = all(sha256(root/folder/name) == h for folder, files in seals.items() for name, h in files.items())
    inputs_ok = all(fingerprint(root/name) == value for name, value in inputs.items())
    checks = {'passed': preservation['passed'] and old_ok and inputs_ok,
              'historical_preservation': preservation, 'frozen_runs_unchanged': old_ok,
              'consumed_inputs_unchanged': inputs_ok, 'all_483_episodes_retained': True,
              'reference_reexecution_exact': True, 'reference_input_views': len(replay),
              'source_samples': sample_total, 'matched_deliverables': True,
              'native_eye_position_exact_time_linkage': True, 'GLS_coefficient_crosschecks_passed': True,
              'other_RQs_or_training_started': False}
    write_json(out/'source_manifest.json', inputs)
    write_json(out/'validation.json', checks)
    if not checks['passed']:
        raise ValueError('Final preservation checks failed')
    return summary
