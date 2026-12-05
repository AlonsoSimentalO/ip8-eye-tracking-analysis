"""Read-only AOI source availability audit, without dwell/transition extraction."""
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile
import hashlib
import re
import numpy as np
import pandas as pd
from ip8.io.tables import export_rows, integer, sqlite_readonly, load_json, write_json
from ip8.provenance.store import fingerprint
from ip8.surveys.sources import file_guard, verify_guard
from ip8.analysis.preparation import write_table


def export_inventory(path, reference_segments, identities):
    """Stream all rows; retain annotation counts, never gaze metrics or identifiers."""
    total, columns, matched = 0, [], 0
    metadata, counts, event_hits = {}, defaultdict(Counter), defaultdict(Counter)
    reference_positions, overlap, row_types, geometry = Counter(), Counter(), Counter(), Counter()
    headers = None
    for row in export_rows(path):
        total += 1
        if headers is None:
            headers = list(row); columns = [k for k in row if k.startswith('AOI[') and k.endswith(']Hit')]
            if not columns: raise ValueError('No AOI hit fields in supplied workbook')
        if list(row) != headers: raise ValueError('Workbook field order changed')
        if not row['EyeTrackerTimestamp'] or not row['GazePointIndex']:
            row_types['non_sample_rows'] += 1
            continue
        key = tuple(row[k] for k in ['ParticipantName', 'RecordingName', 'StudioTestName'])
        rid = identities.get(key)
        if rid is None or rid not in reference_segments: raise ValueError('Unlinked AOI export recording')
        meta, clocks = reference_segments[rid]
        alias = meta['recording_alias']; position = reference_positions[alias]
        if position >= len(clocks) or integer(row['EyeTrackerTimestamp']) != clocks[position]:
            raise ValueError('Export sample differs from previously exact-aligned reference')
        reference_positions[alias] += 1; matched += 1
        metadata[alias] = {'recording_alias': alias, 'recording_id': rid,
                           'person_alias': meta['candidate_person'], 'media': row['MediaName'],
                           'test': row['StudioTestName'], 'fixation_filter': row['FixationFilter']}
        row_types[row['GazeEventType']] += 1
        geometry[tuple(row[k] for k in ['MediaPosX (ADCSpx)', 'MediaPosY (ADCSpx)',
            'MediaWidth', 'MediaHeight', 'RecordingResolution'])] += 1
        hits = 0
        for column in columns:
            value = row[column]
            if value not in ['', '-1', '0', '1']: raise ValueError('Unrecognized source AOI hit code')
            counts[(alias, column)][value or 'blank'] += 1
            if value == '1':
                hits += 1; event_hits[column][row['GazeEventType']] += 1
        overlap[hits] += 1
    if set(reference_positions) != {m['recording_alias'] for m, _ in reference_segments.values()}:
        raise ValueError('Incomplete previously aligned recording coverage')
    for meta, clocks in reference_segments.values():
        if reference_positions[meta['recording_alias']] != len(clocks): raise ValueError('Incomplete reference segment')
    annotation_rows = [{**metadata[alias], 'column': column,
        'blank': count['blank'], 'inactive_minus1': count['-1'], 'active_no_hit0': count['0'],
        'active_hit1': count['1'], 'sample_rows': sum(count.values())}
        for (alias, column), count in sorted(counts.items())]
    return {'file': path.name, 'total_rows': total, 'sample_rows_exact_reference_match': matched,
        'recordings': len(metadata), 'people': len({m['person_alias'] for m in metadata.values()}),
        'persons': sorted({m['person_alias'] for m in metadata.values()}), 'columns': len(headers or []),
        'aoi_columns': columns, 'row_types': dict(row_types),
        'simultaneous_positive_hit_columns': {str(k): v for k, v in sorted(overlap.items())},
        'geometry': [{'values': list(k), 'sample_rows': v} for k, v in geometry.items()],
        'positive_hits_by_event_type': {k: dict(v) for k, v in event_hits.items()},
        'note': 'Counts of existing source annotations only; no dwell, visits, transitions or gaze features computed'}, annotation_rows


def run(root, out):
    root, out = Path(root), Path(out)
    before = file_guard(root); inputs = {}
    def track(p):
        p = Path(p); inputs[p.relative_to(root).as_posix()] = fingerprint(p)
    write_json(out/'preservation_before.json', before)
    base = root/'Ismini/data/ismini_original_data'; dbpath = base/'database.db3'; track(dbpath)
    native, frames, identities = [], [], {}
    ref = root/'runs/2026-11-16_ismini_rq1_phase5_v2_gates1_2/references'
    track(ref/'reference_manifest.json'); refs = load_json(ref/'reference_manifest.json')['segments']
    with sqlite_readonly(dbpath) as db:
        counts = {name: db.execute('SELECT count(*) FROM "'+name+'"').fetchone()[0]
                  for name in ['AOI', 'AOIGroup', 'MovingAoi', 'MovingAoiGroup', 'KeyFrame']}
        for row in db.execute('''SELECT a.MovingAoiId,a.Name,a.MediaId,m.Name AS MediaName,
                m.MediaType,m.TestId,f.FileName FROM MovingAoi a LEFT JOIN Media m USING(MediaId)
                LEFT JOIN File f USING(FileId)'''):
            native.append(dict(row))
        for row in db.execute('SELECT * FROM KeyFrame'):
            vertices = [(float(x), float(y)) for x, y in re.findall(r'\*x:([^*|]+)\*y:([^*|]+)', row['Vertices'])]
            frames.append({'KeyFrameId': row['KeyFrameId'], 'MovingAoiId': row['MovingAoiId'],
                'PointInTime_raw': row['PointInTime'], 'IsCollectingData': row['IsCollectingData'],
                'vertices': len(vertices), 'xmin': min(x for x, y in vertices), 'xmax': max(x for x, y in vertices),
                'ymin': min(y for x, y in vertices), 'ymax': max(y for x, y in vertices),
                'geometry_sha256': hashlib.sha256(repr(vertices).encode()).hexdigest(),
                'time_unit_status': 'raw stored integer; not independently established as keyframe API contract'})
        for m in refs:
            row = db.execute('''SELECT p.Tag,r.Name,t.Name AS TestName FROM Recording r
                JOIN Participant p USING(ParticipantId) JOIN Test t USING(TestId) WHERE RecordingId=?''',
                (m['recording_id'],)).fetchone()
            key = tuple(row[k] for k in ['Tag', 'Name', 'TestName'])
            if key in identities and identities[key] != m['recording_id']: raise ValueError('Ambiguous reference identity')
            identities[key] = m['recording_id']
    write_json(out/'native_aoi_inventory.json', {'counts': counts, 'aois': native, 'keyframes': frames})
    all_exports, all_annotations = [], []
    config = root/'configs/studies/ismini.json'; track(config)
    for part, relative in enumerate(load_json(config)['references'], 1):
        path = root/'Ismini'/relative; track(path); segments = {}
        for m in refs:
            if m['part'] != f'Part{part}': continue
            p = ref/m['file']; track(p)
            with np.load(p) as cached: clocks = cached['clock'].copy()
            segments[m['recording_id']] = m, clocks
        result, annotations = export_inventory(path, segments, identities)
        all_exports.append(result); all_annotations += [{'workbook': path.name, **r} for r in annotations]
        write_json(out/'export_aoi_inventory.json', all_exports)
        print(f'Workbook {part}: {result["sample_rows_exact_reference_match"]} exact-matched sample rows; {len(result["aoi_columns"])} AOI fields', flush=True)
    write_table(out/'existing_annotation_counts', all_annotations)
    imagery = root/'runs/2026-11-19_ismini_rq1_consolidation_v2/imagery'
    for name in ['all_movie_interval_linkage.parquet', 'movie_probes.parquet']:
        track(imagery/name)
    registry_path = root/'runs/2026-11-16_ismini_rq1_phase5_v1/Strict/episode_registry.parquet'; track(registry_path)
    r = pd.read_parquet(registry_path)
    links = pd.read_parquet(imagery/'all_movie_interval_linkage.parquet')
    probes = pd.read_parquet(imagery/'movie_probes.parquet')
    joined = links[links.media_interval_id.isin(r.media_interval_id)].merge(probes, left_on='FileName', right_on='file', validate='many_to_one')
    if len(joined) != 483 or joined.media_interval_id.duplicated().any(): raise ValueError('Movie linkage changed')
    joined['nominal_media_clock_minus_file_seconds'] = (joined.movie_stop_us-joined.movie_start_us)/1e6-joined.source_duration_s
    joined['episode_envelope_minus_file_seconds'] = (joined.stop_us-joined.start_us)/1e6-joined.source_duration_s
    # These are synchronization diagnostics, not corrections or re-estimated gaze intervals.
    write_table(out/'movie_timing_audit', joined[['media_interval_id', 'RecordingId', 'stimulus', 'FileName',
        'media_x_px', 'media_y_px', 'media_width_px', 'media_height_px', 'source_duration_s', 'fps',
        'nominal_media_clock_minus_file_seconds', 'episode_envelope_minus_file_seconds']].to_dict('records'))
    for file in probes.file: track(base/'Movies'/file)
    # Bounded filename/member search; no archive extraction or third-party dependency trees.
    candidates, archives = [], []
    pattern = re.compile(r'aoi|area.?of.?interest|velocity.?chart', re.I)
    for parent in [root/'Ismini/data', root/'Ismini/survey_data/raw', root/'ResourcesFrom13Nov']:
        if not parent.exists(): continue
        for p in parent.rglob('*'):
            if not p.is_file(): continue
            if pattern.search(p.name): candidates.append(p.relative_to(root).as_posix())
            if p.suffix.lower() == '.zip':
                with ZipFile(p) as z:
                    hits = [n for n in z.namelist() if pattern.search(Path(n).name)]
                archives.append({'file': p.relative_to(root).as_posix(), 'matching_members': hits})
    write_json(out/'local_definition_search.json', {'filename_candidates': candidates, 'archive_member_search': archives,
        'scope': 'Ismini/data, Ismini/survey_data/raw, ResourcesFrom13Nov; filenames and ZIP central directories only; no remote inventory'})
    delta = joined.nominal_media_clock_minus_file_seconds
    summary = {'mode': 'read-only source/metadata assessment, not AOI metric extraction',
        'native_aoi_table_counts': counts, 'export_workbooks': all_exports,
        'stimulus_movies': len(probes), 'stimulus_bytes': int(sum((base/'Movies'/n).stat().st_size for n in probes.file)),
        'stimulus_total_seconds': float(probes.source_duration_s.sum()), 'linked_learning_intervals': len(joined),
        'media_clock_minus_file_seconds': {'median': float(delta.median()), 'minimum': float(delta.min()),
            'maximum': float(delta.max()), 'abs_above_0_1_seconds': int((abs(delta) > .1).sum()),
            'abs_above_0_5_seconds': int((abs(delta) > .5).sum())},
        'new_metrics': 0, 'new_models': 0, 'AOI_annotations_created': 0}
    write_json(out/'summary.json', summary)
    (out/'README.md').write_text('''# Ismini AOI feasibility: read-only evidence audit

No dwell times, AOI transitions, fixations, saccades or association models were generated.
Original project files and frozen sample/feature releases remain unchanged.

- `native_aoi_inventory.json`: exact native AOI/media links, keyframe activation and geometric bounds.
- `export_aoi_inventory.json`: complete streamed XLSX field and existing-annotation inventories,
  exactly checked against all 14 previously aligned reference segments. No individual rows or names.
- `existing_annotation_counts.csv/parquet`: source-label counts by pseudonymous recording/AOI only.
  These are not dwell times, visit counts, object annotations or selected analytical features.
- `movie_timing_audit.csv/parquet`: all 483 movie links and clock/file-duration discrepancies.
  Discrepancies are diagnostic, not an inferred linear playback correction or per-frame synchronization.
- `local_definition_search.json`: bounded filename/archive-member search without extracting sources.
- `inputs.json`, `preservation.json` and `run.json`: source fingerprints and integrity evidence.

The scientific interpretation and proposed pilot are in
[the project feasibility report](../../docs/analysis/ismini_aoi_feasibility.md).
Reproduce with `.venv/Scripts/python.exe -B -m ip8 ismini-aoi-audit --output runs/NEW_ismini_aoi_audit`.
''', encoding='utf-8')
    after = verify_guard(root, before)
    if not after['passed']: raise ValueError('Protected original file changed')
    if not all(fingerprint(root/p) == old for p, old in inputs.items()): raise ValueError('Consumed input changed')
    write_json(out/'inputs.json', inputs); write_json(out/'preservation.json', after)
    return {'workbooks': len(all_exports), 'sample_rows': sum(x['sample_rows_exact_reference_match'] for x in all_exports),
            'movies': len(probes), 'new_metrics': 0, 'preserved_originals': after['passed']}
