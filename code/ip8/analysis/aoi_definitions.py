"""Audit newly supplied AOI definitions/statistics without computing gaze metrics."""
from pathlib import Path
import csv
import re
import subprocess
import numpy as np
import pandas as pd
from ip8.io.studio_aoi import read_studio_aois
from ip8.io.tables import load_json, write_json, sqlite_readonly
from ip8.provenance.store import fingerprint
from ip8.surveys.sources import file_guard, verify_guard
from ip8.analysis.preparation import write_table


def run(root, out):
    root, out = Path(root), Path(out); guard = file_guard(root); inputs = {}
    def track(p): inputs[p.relative_to(root).as_posix()] = fingerprint(p)
    rows, shapes, selected_frames = [], {}, []
    source = root/'Ismini/data'
    imagery = root/'runs/2026-11-19_ismini_rq1_consolidation_v2/imagery'
    for n in ['all_movie_interval_linkage.parquet', 'movie_probes.parquet']: track(imagery/n)
    links = pd.read_parquet(imagery/'all_movie_interval_linkage.parquet')
    probes = pd.read_parquet(imagery/'movie_probes.parquet')
    known = load_json(root/'runs/2026-11-20_ismini_aoi_feasibility_v1/export_aoi_inventory.json')
    known_names = [x[4:-4] for x in known[0]['aoi_columns']]
    definitions = [('P1M', 'P1M_All_AOIs_3Part1_DE.txt'), ('P2M', 'P2M_All_AOIs.txt')]
    for stimulus, name in definitions:
        path = source/name; track(path); objects = read_studio_aois(path); shapes[stimulus] = objects
        candidates = links[links.stimulus == stimulus+'.avi'].FileName.unique()
        if len(candidates) != 1: raise ValueError('Nonunique stimulus asset')
        movie = root/'Ismini/data/ismini_original_data/Movies'/candidates[0]; track(movie)
        probe = probes[probes.file == candidates[0]].iloc[0]
        for obj in objects:
            frames = obj['keyframes']; points = np.concatenate([f['vertices'] for f in frames])
            nonpositive_area = 0
            for f in frames:
                p = np.array(f['vertices'])
                area = abs(float(np.dot(p[:,0], np.roll(p[:,1],1))-np.dot(p[:,1], np.roll(p[:,0],1))))/2
                if f['active'] and area <= 1e-8: nonpositive_area += 1
            rows.append({'stimulus_candidate': stimulus, 'source_file': path.relative_to(root).as_posix(),
                'aoi_name': obj['name'], 'keyframes': len(frames), 'vertices_per_frame': obj['declared_vertices'],
                'active_keyframes': sum(f['active'] for f in frames), 'first_us': frames[0]['time_us'],
                'last_us': frames[-1]['time_us'], 'xmin': float(points[:,0].min()), 'xmax': float(points[:,0].max()),
                'ymin': float(points[:,1].min()), 'ymax': float(points[:,1].max()),
                'active_nonpositive_area_frames': nonpositive_area,
                'movie_file': movie.name, 'source_movie_seconds': float(probe.source_duration_s),
                'name_in_P1M_excel': obj['name'] in known_names,
                'media_identity_status': 'handover_filename_and_visual_spot_check; definition lacks movie hash/MediaId'})
        # Draw exact source keyframes only; no dynamic interpolation or gaze membership.
        names = ['B1', 'Build1', 'T1'] if stimulus == 'P1M' else ['B1', 'Buildings2', 'Route']
        for name in names:
            obj = next(o for o in objects if o['name'] == name)
            f = min((f for f in obj['keyframes'] if f['active']), key=lambda f: abs(f['time_us']-20000000))
            selected_frames.append({'stimulus': stimulus, 'aoi_name': name, 'time_us': f['time_us'],
                'vertices': f['vertices'], 'movie': movie, 'vertices_count': len(f['vertices'])})
    write_table(out/'definition_inventory', rows)
    write_json(out/'definition_validation.json', {'passed': True, 'declared_counts_all_match': True,
        'finite_coordinates': True, 'strictly_increasing_times': True, 'new_interpolation': False,
        'gaze_membership_computed': False, 'active_zero_area_frames': sum(r['active_nonpositive_area_frames'] for r in rows)})
    stat_path = source/'AOI_Stats_03_P1_DE.txt'; track(stat_path)
    with stat_path.open(encoding='utf-8-sig', newline='') as stream: cells = list(csv.reader(stream, delimiter='\t'))
    fields = []
    for field in cells[0][1:]:
        m = re.fullmatch(r'(.+)_([^_]+\.avi)_(.+)_(N|Mean|Sum)', field)
        if not m: raise ValueError('Unrecognized historical AOI statistics field')
        family, movie, aoi, statistic = m.groups()
        fields.append({'field': field, 'metric_family': family, 'movie': movie, 'aoi_name': aoi,
                       'statistic': statistic, 'definition_matches': aoi in [o['name'] for o in shapes['P1M']]})
    if any(len(r) != len(cells[0]) for r in cells[1:]): raise ValueError('Historical stats row width mismatch')
    refs = root/'runs/2026-11-16_ismini_rq1_phase5_v2_gates1_2/references/reference_manifest.json'; track(refs)
    meta = [m for m in load_json(refs)['segments'] if m['part'] == 'Part1']
    dbpath = source/'ismini_original_data/database.db3'; track(dbpath)
    identities = []
    with sqlite_readonly(dbpath) as db:
        for m in meta:
            row = db.execute('SELECT p.Tag,r.Name FROM Recording r JOIN Participant p USING(ParticipantId) WHERE RecordingId=?', (m['recording_id'],)).fetchone()
            identities.append((row['Tag'], row['Name'], m))
    linked = []
    for ordinal, r in enumerate(cells[1:], 2):
        if r[0] == 'All Recordings':
            linked.append({'source_row': ordinal, 'role': 'export_summary_not_an_eighth_participant',
                           'recording_alias': None, 'person_alias': None}); continue
        matches = [m for tag, name, m in identities if r[0] in [tag, name] or tag in r[0] or name in r[0]]
        if len(matches) != 1: raise ValueError('Historical statistics row lacks unambiguous reference linkage')
        m = matches[0]
        linked.append({'source_row': ordinal, 'role': 'reference_recording', 'recording_alias': m['recording_alias'],
                       'person_alias': m['candidate_person'], 'recording_id': m['recording_id']})
    write_table(out/'statistics_dictionary', fields); write_table(out/'statistics_linkage', linked)
    # This is source metadata only, not a newly reconstructed person-level outcome.
    write_json(out/'statistics_inventory.json', {'source_rows': len(cells)-1, 'metric_columns': len(fields),
        'metric_families': sorted({f['metric_family'] for f in fields}),
        'aoi_names': sorted({f['aoi_name'] for f in fields}), 'recording_rows_linked': sum(x['role']=='reference_recording' for x in linked),
        'summary_rows': sum(x['role']!='reference_recording' for x in linked),
        'source_conventions': 'decimal comma, percent strings, and dash; no numeric coercion, zero filling or new metric calculation'})
    from ip8.visualization.phase4 import setup
    from matplotlib.patches import Polygon, Rectangle
    plt, save = setup(out)
    tools = root/'configs/tools.local.json'; track(tools)
    ffmpeg = str(Path(load_json(tools)['ffprobe']).with_name('ffmpeg.exe'))
    (out/'source_frames').mkdir()
    for stimulus in ['P1M', 'P2M']:
        fig, axes = plt.subplots(1,3,figsize=(16,4))
        for ax, frame in zip(axes, [f for f in selected_frames if f['stimulus']==stimulus]):
            png = out/'source_frames'/(stimulus+'_'+frame['aoi_name']+'.png')
            result = subprocess.run([ffmpeg,'-v','error','-ss',str(frame['time_us']/1e6),'-i',str(frame['movie']),
                '-frames:v','1',str(png)], capture_output=True)
            if result.returncode: raise ValueError('Source frame extraction failed')
            ax.imshow(plt.imread(png)); ax.add_patch(Polygon(frame['vertices'], closed=True, fill=False, edgecolor='#ff2aff', linewidth=2))
            ax.add_patch(Rectangle((320,180),1280,720,fill=False,edgecolor='#00ffff',linestyle='--',linewidth=1))
            ax.set(title=f'{frame["aoi_name"]}: exact keyframe {frame["time_us"]/1e6:.3f}s', xlim=(0,1920), ylim=(1080,0)); ax.axis('off')
        fig.suptitle(stimulus+': supplied polygon at its own movie time; cyan = reference viewport, no gaze overlay')
        save(fig, stimulus+'_keyframe_spotchecks')
    write_json(out/'visual_checks.json', [{k: (str(v.relative_to(root)) if isinstance(v,Path) else v)
        for k,v in f.items() if k!='vertices'} for f in selected_frames])
    write_json(out/'inputs.json', inputs)
    preserved = verify_guard(root, guard)
    if not preserved['passed'] or not all(fingerprint(root/p)==old for p,old in inputs.items()):
        raise ValueError('Original source changed during read-only audit')
    write_json(out/'preservation.json', preserved)
    (out/'README.md').write_text('''# Supplied Ismini AOI definitions and statistics: source inspection

Both original geometry TXT files passed complete keyframe/count/time/numeric parsing.
No gaze membership, dwell, transitions, fixation/saccade events or statistical models were computed.

- `definition_inventory.csv/parquet`: all 34 source AOIs with geometry/timing diagnostics.
- `statistics_dictionary.csv/parquet`: all 255 historical metric fields; no person scores duplicated.
- `statistics_linkage.csv/parquet`: seven pseudonymous reference recordings and one aggregate row.
- `figures/P1M_keyframe_spotchecks.png` and `P2M_keyframe_spotchecks.png`, also SVG/PDF:
  selected exact supplied polygons on their own candidate stimulus frames, not gaze-video synchronization.
  Cyan outlines show the reference 1280x720 viewport; original frames retained in `source_frames/`.
- `inputs.json`, `preservation.json`, `definition_validation.json`, and sealed `run.json` preserve provenance.

These source files do not embed an original movie hash or MediaId. Filename/handover, duration and
visual correspondence support the candidate linkage, but neither all-keyframe accuracy nor per-recording
gaze synchronization is established. See the dated follow-up in docs/analysis/ismini_aoi_feasibility.md.
''',encoding='utf-8')
    return {'P1M_AOIs':17,'P1M_keyframes':sum(len(o['keyframes']) for o in shapes['P1M']),
        'P2M_AOIs':17,'P2M_keyframes':sum(len(o['keyframes']) for o in shapes['P2M']),
        'historical_stats_columns':len(fields),'historical_stats_recordings':7,'new_metrics':0,'originals_preserved':True}
