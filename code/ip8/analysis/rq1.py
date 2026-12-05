"""Ismini phases 1-2: supplied-score linkage and descriptive support, no features."""
from pathlib import Path
import collections
import re
import numpy as np
import pyarrow.parquet as pq
from ip8.io.tables import load_json, read_csv, write_json, write_csv
from ip8.provenance.store import fingerprint, sha256
from ip8.surveys.sources import file_guard, verify_guard
from ip8.studies import Study
from .preparation import supplied_table, supplied_number, descriptive, range_overlap, write_table


def prepare(root, out, config_path):
    root = Path(root); out = Path(out); config = load_json(config_path)
    if config['study'] != 'ismini':
        raise ValueError('This analysis specification is validated for Ismini only')
    study = Study(root, 'ismini'); base = root/config['handover_root']
    guard = file_guard(root); write_json(out/'preservation_before.json', guard)
    inputs = {}

    def track(path):
        path = Path(path); inputs[path.relative_to(root).as_posix()] = fingerprint(path)
        return path

    track(config_path); track(study.config_path); track(study.manifest_path)
    track(study.base/study.config['intervals'])
    for key in ['coverage', 'recording_links', 'reconstruction_coverage', 'movie_quality', 'quality_methods', 'survey_coverage', 'handover_manifest']:
        track(root/config[key])
    for relative in ['READ_ME.docx', 'References/Eye-movement Analysis Leticia Handover.docx']:
        track(base/relative)
    expected_hashes = {r['destination']: r['sha256'] for r in read_csv(root/config['handover_manifest']) if r['destination']}
    views = {}; warnings = []; score_provenance = []
    for relative in config['score_views']:
        path = track(base/relative)
        if inputs[path.relative_to(root).as_posix()]['sha256'] != expected_hashes[path.relative_to(root).as_posix()]:
            raise ValueError('Supplied score source differs from integrated manifest')
        rows, extra = supplied_table(path)
        if extra: warnings.append({'source': relative, 'issue': 'Leading unlabelled export index explicitly named _source_row_index; original unchanged.'})
        views[relative] = {r['candidate_code']: r for r in rows}
        # Each preserved source view stays separate; never stack as participants.
        write_table(out/'phase1/source_views'/relative.replace('/', '__').replace('.txt', ''), rows)
    reference = views[config['score_reference']]
    coverage = {r['study_code']: r for r in read_csv(root/config['coverage'])}
    survey = {r['source_code']: r for r in read_csv(root/config['survey_coverage'])}
    if set(reference) != set(coverage) or len(reference) != config['expected_source_codes']:
        raise ValueError('Supplied-score/reference cohort sets disagree')
    comparisons = []; conflicts = []
    for relative, view in views.items():
        for code, row in view.items():
            if code not in reference: raise ValueError('Unknown score-view participant')
            for field in config['scores']:
                value = supplied_number(row[field], **config['scores'][field])
                matches = value == supplied_number(reference[code][field], **config['scores'][field])
                evidence = {'candidate_code': code, 'field': field, 'source_view': relative,
                            'source_value': row[field], 'agrees_with_reference': matches}
                comparisons.append(evidence)
                if not matches: conflicts.append(evidence)
    write_csv(out/'phase1/score_view_comparisons.csv', comparisons)
    write_json(out/'phase1/conflicts.json', conflicts)
    if conflicts: raise ValueError('Conflicting supplied scores require review; no priority override applied')
    people = []
    for code, row in sorted(reference.items()):
        previous = coverage[code]; raw = survey[code]
        participant = {'candidate_code': code, 'person_alias': previous['candidate_person_key'],
                       'age_group': 'Younger' if code.startswith('Y') else 'Older',
                       'age_group_evidence': 'Explicit Y/O meaning in supplied handover; grouping is not an inferred exact age.',
                       'native_person_link_status': 'Existing code-based candidate mapping; physical identity not independently verified',
                       'source_participant_code': row['Participants'], 'source_order_group': row['source_order_group'],
                       'source_visit_label': row['source_visit_label'], 'exact_age_years': None,
                       'score_status': 'historical_supplied_not_independently_rescored',
                       'ability_administration_context': 'Handover describes W1 administration, not a verified pre-learning baseline',
                       'source_file': (base/config['score_reference']).relative_to(root).as_posix(),
                       'source_sha256': inputs[(base/config['score_reference']).relative_to(root).as_posix()]['sha256'],
                       'source_csv_record_ordinal': row['source_csv_record_ordinal'], 'source_export_row_index': row['_source_row_index'],
                       'MRT_raw_submissions_retained': int(raw['MRT_submissions']),
                       'MRT_raw_any_response': raw['MRT_has_any_response'] == 'True',
                       'VSM_raw_submissions_retained': int(raw['VSM_submissions']),
                       'VSM_raw_any_test_response': raw['VSM_has_any_response'] == 'True',
                       **{phase+'_recordings': int(previous[phase]) for phase in ['Part1', 'Part2', '1W']}}
        for field, bounds in config['scores'].items():
            participant[field] = supplied_number(row[field], **bounds)
            participant[field+'_source_string'] = row[field]
            score_provenance.append({'person_alias': participant['person_alias'], 'candidate_code': code,
                                     'field': field, 'source_column': field, 'source_string': row[field],
                                     'source_file': participant['source_file'], 'source_sha256': participant['source_sha256'],
                                     'source_csv_record_ordinal': row['source_csv_record_ordinal'],
                                     'supplied_views_agree': True, 'independently_rescored': False})
        people.append(participant)
    people_by_code = {p['candidate_code']: p for p in people}
    if dict(collections.Counter(p['age_group'] for p in people)) != config['expected_groups']:
        raise ValueError('Unexpected documented age-group counts')
    write_table(out/'phase1/participants_scores', people)
    write_table(out/'phase1/score_provenance', score_provenance)
    write_json(out/'phase1/parsing_warnings.json', warnings)
    write_json(out/'protocol.json', config)
    write_json(out/'phase1/score_dictionary.json', {
        'MRT40': {'meaning': 'Supplied mental-rotation total', 'range': [0, 40], 'unit': 'historical test points'},
        'VSM24': {'meaning': 'Supplied visuospatial-memory total', 'range': [-24, 24], 'unit': 'historical penalized test points; exact EN/DE penalty unresolved'},
        'age_group': {'meaning': 'Younger/Older from documented Y/O source-code meaning', 'exact_ages_imputed': False},
        'quality': {'primary': 'At least one eye with native validity 0 and finite XY; denominator all native rows in the named learning interval',
                    'on_display': 'Adds existing continuous screen bounds', 'time_weighted': False, 'calibration_accuracy_verified': False},
        'notes': ['No median splits, imputation, score standardization, raw-submission choice or new task-performance composite.',
                  'Other original source fields are retained in separate source views, not promoted to validated RQ1 covariates.']})

    links = read_csv(root/config['recording_links']); records = {r.recording_id: r for r in study.recordings()}
    if len(links) != len(records) or len({r['recording_id'] for r in links}) != len(records):
        raise ValueError('Recording registry keys do not reconcile')
    registry = []; link_by_id = {}
    for link in links:
        record = records[link['recording_id']]; code = link['study_code']; person = people_by_code.get(code)
        if record.participant_id != link['participant_id'] or record.database_valid != (link['database_valid'] == 'True'):
            raise ValueError('Exact native participant/recording linkage disagreement')
        if record.samples != int(link['recovered_samples']) or pq.ParquetFile(record.parquet).metadata.num_rows != record.samples:
            raise ValueError('Recovered sample/footer count mismatch')
        if link['candidate_person_key'] and (not person or link['candidate_person_key'] != person['person_alias']):
            raise ValueError('Existing candidate-person link disagreement')
        prefix = re.match(r'^(\d{2})', link['test_label'])
        source_order_match = int(prefix[1]) == person['source_order_group'] if prefix and person else None
        row = {**link, 'canonical_recording_key': record.key, 'recording_alias': record.alias,
               'parquet_path_from_project_root': record.parquet.relative_to(root).as_posix(),
               'native_source_path_from_project_root': record.native.relative_to(root).as_posix(),
               'score_link_present': bool(person), 'age_group': person['age_group'] if person else None,
               'source_order_vs_test_prefix_match': source_order_match,
               'identity_evidence': 'Native participant/recording foreign key exact; candidate-code interpretation retained'}
        registry.append(row); link_by_id[record.recording_id] = row
    write_table(out/'phase1/recording_registry', registry)
    media = {r['media_interval_id']: r for r in study.interval_rows()}
    if len(media) != len(study.interval_rows()): raise ValueError('Duplicate native interval keys')
    census = []; seen = set()
    for q in read_csv(root/config['movie_quality']):
        key = q['media_interval_id']; m = media[key]; rec = link_by_id[q['recording_id']]
        if key in seen: raise ValueError('Repeated interval in historical quality table')
        seen.add(key)
        if not rec['database_valid'] == 'True' or rec['session_label'] not in ['Part1', 'Part2']:
            raise ValueError('Learning interval does not have supported source context')
        if m['recording_id'] != q['recording_id'] or m['stimulus'].removesuffix('.avi') != q['stimulus']:
            raise ValueError('Interval stimulus/recording mismatch')
        if m['route_code'] != q['route'] or m['condition_code'] != q['condition']:
            raise ValueError('Route or style meaning changed')
        for field in ['start_us', 'stop_us']:
            if m[field] != int(q[field]): raise ValueError('Native interval boundary mismatch')
        n = int(q['samples']); any_valid = int(q['code0_any']); on_display = int(q['code0_any_on_screen'])
        both = int(q['code0_both'])
        if n != m['recovered_samples'] or not 0 <= on_display <= any_valid <= n or not 0 <= both <= any_valid:
            raise ValueError('Interval counts do not reconcile')
        if sum(int(q['validity_pair_'+p]) for p in ['00', '04', '13', '22', '31', '40', '44']) != n:
            raise ValueError('Validity-pair count denominator mismatch')
        pct = 100*any_valid/n if n else None
        if n and abs(pct-float(q['code0_any_pct_all_samples'])) > 1e-9:
            raise ValueError('Historical availability percentage mismatch')
        code = q['study_code']; person = people_by_code.get(code)
        if code != rec['study_code'] or q['phase'] != rec['session_label']:
            raise ValueError('Historical interval/person context disagreement')
        row = {'media_interval_id': key, 'recording_id': q['recording_id'], 'recording_alias': rec['recording_alias'],
               'native_participant_id': rec['participant_id'], 'canonical_recording_key': rec['canonical_recording_key'],
               'parquet_path': rec['parquet_path_from_project_root'], 'candidate_code': code or None,
               'person_alias': person['person_alias'] if person else q['analysis_person'],
               'age_group': person['age_group'] if person else None, 'phase': q['phase'], 'stimulus': q['stimulus'],
               'route': q['route'], 'condition': q['condition'], 'start_us': m['start_us'], 'stop_us': m['stop_us'],
               'interval_envelope_seconds': (m['stop_us']-m['start_us'])/1e6,
               'samples': n, 'code0_any': any_valid, 'code0_both': both, 'code0_any_on_screen': on_display,
               'availability_percent': pct, 'on_display_percent': 100*on_display/n if n else None,
               'ambiguous_samples': int(q['ambiguous_movie_interval']), 'score_link_present': bool(person),
               'registry_scope': 'candidate_linked_learning' if person else 'unclassified_learning_retained',
               'mapping_evidence': 'Existing candidate-code mapping plus exact MediaSeq/Recording keys; no new person inference',
               'quality_source': config['movie_quality'], 'quality_policy': study.config['quality_policy']}
        if n and abs(100*on_display/n-float(q['code0_any_on_screen_pct_all_samples'])) > 1e-9:
            raise ValueError('Historical screen-availability mismatch')
        census.append(row)
    if seen != set(media): raise ValueError('Native interval census not exhaustive')
    write_table(out/'phase2/learning_interval_census', census)
    actual = {}; unknown = []
    for row in census:
        if not row['score_link_present']:
            unknown.append(row); continue
        key = row['candidate_code'], row['stimulus']
        if key in actual: raise ValueError('Multiple captured learning episodes require explicit attempt review')
        actual[key] = row
    grid = []; persons_support = []; person_style = []
    existing_coverage = {r['study_code']: r for r in read_csv(root/config['reconstruction_coverage'])}
    for p in people:
        code = p['candidate_code']; local = []
        for stimulus in config['expected_stimuli']:
            row = actual.get((code, stimulus)); expected = existing_coverage[code]
            if int(expected[stimulus+'_presentations']) != int(row is not None):
                raise ValueError('Episode presence differs from reconstruction coverage')
            if int(expected[stimulus+'_samples']) != (row['samples'] if row else 0):
                raise ValueError('Episode sample total differs from reconstruction coverage')
            base_row = row or {'candidate_code': code, 'person_alias': p['person_alias'], 'age_group': p['age_group'],
                               'stimulus': stimulus, 'route': stimulus[:2], 'condition': stimulus[2]}
            grid.append({**base_row,
                         'captured': row is not None, 'MRT40': p['MRT40'], 'VSM24': p['VSM24'],
                         'support_status': 'captured_quality_described_not_feature_eligible' if row else 'no_strictly_mapped_movie_interval',
                         'feature_eligibility_decided': False})
            if row: local.append(row)
        summary = {**p, 'expected_learning_episodes': len(config['expected_stimuli']), 'captured_learning_episodes': len(local),
                   'all_six_captured': len(local) == len(config['expected_stimuli']),
                   'learning_samples': sum(r['samples'] for r in local)}
        summary['learning_any_code0_percent'] = 100*sum(r['code0_any'] for r in local)/summary['learning_samples'] if summary['learning_samples'] else None
        persons_support.append(summary)
        for style in config['styles']:
            selected = [r for r in local if r['condition'] == style]; n = sum(r['samples'] for r in selected)
            person_style.append({'candidate_code': code, 'person_alias': p['person_alias'], 'age_group': p['age_group'], 'condition': style,
                                 'captured_routes': len(selected), 'expected_routes': 2, 'samples': n,
                                 'code0_any': sum(r['code0_any'] for r in selected),
                                 'availability_percent': 100*sum(r['code0_any'] for r in selected)/n if n else None,
                                 'on_display_percent': 100*sum(r['code0_any_on_screen'] for r in selected)/n if n else None,
                                 'weighting': 'native sample-weighted within participant/style; each person has one summary'})
    write_table(out/'phase2/participant_episode_support', grid)
    write_table(out/'phase2/participants_joint_support', persons_support)
    write_table(out/'phase2/person_style_quality', person_style)
    # Retain every recording/attempt in a separate registry, including no-learning captures.
    count_by_record = collections.Counter(r['recording_id'] for r in census)
    write_csv(out/'phase2/recording_scope_ledger.csv', [{**r, 'observed_learning_intervals': count_by_record[r['recording_id']],
              'scope_reason': 'learning intervals available' if count_by_record[r['recording_id']] else
              'no recorded learning-video interval; retained, not excluded for low quality'} for r in registry])
    stats = []; overlap = {}; support = []
    for score in config['scores']:
        groups = {g: [p[score] for p in people if p['age_group'] == g] for g in config['expected_groups']}
        overlap[score] = range_overlap(groups)
        for group, values in groups.items(): stats.append({'field': score, 'age_group': group, **descriptive(values)})
    for group in config['expected_groups']:
        local = [p for p in people if p['age_group'] == group]
        overlap.setdefault('joint_common_range_rectangle', {})[group] = sum(all(overlap[f]['lower'] <= p[f] <= overlap[f]['upper'] for f in config['scores']) for p in local)
    write_csv(out/'phase2/score_descriptives.csv', stats); write_json(out/'phase2/score_overlap.json', overlap)
    for group in config['expected_groups']:
        for style in config['styles']:
            local = [r for r in census if r['age_group'] == group and r['condition'] == style]
            n = sum(r['samples'] for r in local); values = [r['availability_percent'] for r in local]
            row = {'age_group': group, 'condition': style, 'episodes': len(local), 'participants': len({r['candidate_code'] for r in local}),
                   'samples': n, 'sample_pooled_availability_percent': 100*sum(r['code0_any'] for r in local)/n,
                   'sample_pooled_on_display_percent': 100*sum(r['code0_any_on_screen'] for r in local)/n,
                   'episode_availability_median_percent': float(np.median(values)), 'episode_availability_minimum_percent': min(values)}
            for threshold in config['descriptive_support_markers_percent']:
                row[f'episodes_at_or_above_{threshold}pct'] = sum(v >= threshold for v in values)
            support.append(row)
    write_csv(out/'phase2/quality_by_age_style.csv', support)
    exceptions = []
    for row in unknown: exceptions.append({'case': row['person_alias'], 'kind': 'unclassified_interval', 'reference': row['media_interval_id'], 'action': 'retained outside candidate summaries; no code inference'})
    for row in grid:
        if not row['captured']: exceptions.append({'case': row['candidate_code'], 'kind': 'missing_episode', 'reference': row['stimulus'], 'action': 'explicit missing; no gap filling or U02 reassignment'})
    for p in people:
        if not p['VSM_raw_any_test_response']: exceptions.append({'case': p['candidate_code'], 'kind': 'supplied_VSM_without_recovered_raw_test_answers', 'reference': p['source_file'], 'action': 'supplied score retained with provenance; raw reconstruction not claimed'})
    for row in registry:
        if row['source_order_vs_test_prefix_match'] is False:
            exceptions.append({'case': row['study_code'], 'kind': 'source_order_vs_recorded_test_prefix', 'reference': row['recording_id'], 'action': 'actual interval chronology retained; no source-label repair'})
    write_csv(out/'phase2/discrepancy_and_scope_ledger.csv', exceptions)
    summary = {'date': config['date'], 'people_with_supplied_scores': len(people), 'age_groups': dict(collections.Counter(p['age_group'] for p in people)),
               'expected_candidate_learning_episodes': len(grid), 'captured_candidate_learning_episodes': len(actual),
               'missing_candidate_learning_episodes': len(grid)-len(actual), 'people_all_six': sum(p['all_six_captured'] for p in persons_support),
               'unclassified_learning_intervals_retained': len(unknown), 'all_learning_intervals': len(census),
               'candidate_learning_samples': sum(r['samples'] for r in actual.values()), 'all_learning_samples': sum(r['samples'] for r in census),
               'recordings_registered_and_footer_verified': len(registry), 'score_view_comparisons': len(comparisons), 'score_conflicts': 0,
               'supplied_VSM_without_raw_test_answers': [p['candidate_code'] for p in people if not p['VSM_raw_any_test_response']],
               'source_order_vs_test_prefix_mismatches': sum(r['source_order_vs_test_prefix_match'] is False for r in registry),
               'quality_by_age_style': support, 'score_descriptives': stats, 'score_overlap': overlap,
               'participant_exclusions_applied': False, 'raw_submissions_selected': False,
               'feature_extraction_performed': False, 'models_or_inferential_tests_performed': False,
               'gaze_sample_payloads_read': False, 'gate_A': 'Phases 1-2 completed; proceed to a bounded feature pilot only after review. Quality differences remain substantive; no eligibility threshold frozen.'}
    write_json(out/'summary.json', summary)
    from ip8.visualization.rq1 import render
    render(out, config, people, grid, person_style, summary)
    from .rq1_report import document
    document(root, out, config, people, registry, grid, census, summary)
    unchanged = [name for name, old in inputs.items() if fingerprint(root/name) != old]
    preservation = verify_guard(root, guard)
    checks = {'passed': not unchanged and preservation['passed'], 'consumed_inputs_changed': unchanged,
              'historical_preservation': preservation, 'supplied_score_strings_and_views_retained': True,
              'score_views_agree': True, 'native_registry_and_footer_counts_agree': True,
              'every_movie_interval_reconciled': True, 'missing_capture_is_null_not_zero_quality': True,
              'parquet_roundtrips_passed': True, 'sample_payloads_read': False,
              'no_features_models_or_exclusions': True}
    write_json(out/'source_manifest.json', {'inputs': inputs, 'study_provenance': study.provenance(), 'configuration': config})
    write_json(out/'validation.json', checks)
    if not checks['passed']: raise ValueError('Preparation changed historical inputs')
    return {k: v for k, v in summary.items() if k not in ['quality_by_age_style', 'score_descriptives', 'score_overlap']}
