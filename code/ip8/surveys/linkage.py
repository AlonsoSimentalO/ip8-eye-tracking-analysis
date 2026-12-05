"""Reuse published person/recording sidecars without resolving human ambiguity."""
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile
from ip8.io.tables import read_csv, sqlite_readonly
from ip8.studies import Study
from .responses import canonical_code, csv_export


class Cohort:
    def __init__(self, root, name, config):
        self.root = Path(root); self.name = name; self.config = config
        self.study = Study(root, name); self.base = self.study.base
        self.inputs = {self.study.config_path, self.study.manifest_path,
                       self.base/config['identity']}
        self.people = {}; self.records = defaultdict(list); self.tags = defaultdict(set)
        self.context = defaultdict(set); self.legacy = {}
        catalog = {r.recording_id:r for r in self.study.recordings()}
        self.dates = {}
        for project, folder in self.study.config['native_projects'].items():
            database = self.base/folder/'database.db3'; self.inputs.add(database)
            with sqlite_readonly(database) as db:
                tag_by_id = {r['ParticipantId']:r['Tag'] for r in db.execute('SELECT ParticipantId,Tag FROM Participant')}
                for row in db.execute('SELECT RecordingId,CreationDate FROM Recording'):
                    value = row['CreationDate']
                    self.dates[(project,row['RecordingId'])] = datetime.strptime(value[:19], '%Y-%m-%d %H:%M:%S')
            for rec in catalog.values():
                if rec.project == project:
                    self.tags[tag_by_id.get(rec.participant_id,'')].add(rec.participant_id)
        if name == 'ismini':
            for row in read_csv(self.base/config['identity']):
                code = row['study_code']
                if not canonical_code(name,code): continue
                self.people[code] = {'person_key':'IS:'+row['candidate_person_key'], 'person_alias':row['candidate_person_key'],
                                     'source_code':code, 'role':'primary', 'group':code[0]}
                rec = catalog[row['recording_id']]
                self.records[code].append({'record':rec, 'phase':row['session_label']})
            source = self.base/config['task_context']; self.inputs.add(source)
            for row in read_csv(source): self.context[row['recording_id']].add(row['page_category'])
        elif name == 'tobias':
            for row in read_csv(self.base/config['identity']):
                code = row['candidate_code']
                if not code: continue
                project, source = code.split(':',1)
                primary = project=='VS' and source.startswith('VS') and 1<=int(source[2:])<=33
                self.people[code] = {'person_key':'TC:'+code, 'person_alias':'TC-'+code.replace(':','-'),
                                     'source_code':source, 'role':'primary' if primary else 'auxiliary', 'group':project}
            source = self.base/config['recordings']; self.inputs.add(source)
            for row in read_csv(source):
                if row['candidate_code'] in self.people:
                    self.records[row['candidate_code']].append({'record':catalog[row['recording_key'].split(':')[-1]], 'phase':'single_visit'})
            source = self.base/config['task_context']; self.inputs.add(source)
            for row in read_csv(source): self.context[row['recording_key']].add(row['activity_code'])
        else:
            for row in read_csv(self.base/config['identity']):
                self.people[row['study_code']] = {'person_key':row['study_alias'], 'person_alias':row['study_alias'],
                                                  'source_code':row['study_code'], 'role':'primary', 'group':row['condition_code']}
            source = self.base/config['recordings']; self.inputs.add(source)
            for row in read_csv(source):
                self.records[row['study_code']].append({'record':catalog[row['recording_key'].split(':')[-1]], 'phase':'post_calibration_capture'})
            self._legacy_vsm()
        primary = sum(p['role']=='primary' for p in self.people.values())
        if primary != config['expected_primary_people']:
            raise ValueError(f'{name}: primary cohort does not reproduce published mapping')

    def _legacy_vsm(self):
        old_archive = self.base/self.config['legacy_archive']
        old_table = self.base/self.config['legacy_vsm']
        self.inputs.update([old_archive,old_table])
        published = read_csv(old_table)
        with ZipFile(old_archive) as archive:
            _,_,rows,_ = csv_export(archive.read(self.config['legacy_member']))
        if len(rows)!=len(published): raise ValueError('Legacy Rebecca VSM row count differs')
        for row, prior in zip(rows,published):
            values = [prior[f'training_item_{j}'] for j in range(1,4)] + [prior[f'test_item_{j:02d}'] for j in range(1,25)]
            if values != row[10:37]: raise ValueError('Legacy VSM source/derived answers differ')
            if row[0] in self.legacy: raise ValueError('Duplicate legacy respondent ID requires review')
            self.legacy[row[0]] = {'values':row[9:], 'response_alias':prior['response_alias'],
                                   'path':old_table.relative_to(self.root).as_posix(),
                                   'source_archive':old_archive.relative_to(self.root).as_posix(),
                                   'source_member':self.config['legacy_member']}

    def person(self, raw, info):
        code = canonical_code(self.name,raw)
        key = info['source_project']+':'+code if self.name=='tobias' and code else code
        person = self.people.get(key)
        if not person: return None, key, 'unmatched_or_outside_reconstructed_cohort'
        method = 'literal_native_tag' if raw in self.tags else 'exact_source_code' if self.name=='rebecca' and raw==code else 'documented_code_normalization'
        return person, key, method

    def recording_links(self, key, info):
        if key not in self.people: return []
        candidates = self.records[key]; result = []
        if self.name=='tobias' and info['activity']:
            observed = [r for r in candidates if info['activity'] in self.context[r['record'].project+':'+r['record'].recording_id]]
            # Exact recorded questionnaire context narrows repeats; otherwise keep
            # encoding-only alternatives explicit, without claiming test capture.
            candidates = observed or [r for r in candidates if info['condition'] in self.context[r['record'].project+':'+r['record'].recording_id]]
        for item in candidates:
            rec = item['record']; task = False; encoding = False
            if self.name=='ismini':
                if info['phase']=='1W' and item['phase']!='1W': continue
                if info['phase']=='initial' and item['phase'] not in ['Part1','Part2']: continue
                if info['phase']=='Part2' and item['phase']!='Part2': continue
                labels = self.context[rec.recording_id]
                if info['activity']:
                    task = info['activity']+' questionnaire' in labels
                    if not task: continue
                    encoding = True
                elif info['family']=='recall_followup': task = 'one-week final questionnaire' in labels
                elif info['family']=='final_initial': task = 'initial final questionnaire' in labels
            elif self.name=='tobias':
                labels = self.context[rec.project+':'+rec.recording_id]; task = bool(info['activity'] and info['activity'] in labels)
                encoding = bool(info['condition'] and info['condition'] in labels)
            date = self.dates.get((rec.project,rec.recording_id))
            result.append({'recording_key':rec.key, 'recording_alias':rec.alias,
                           'native_participant_id':rec.participant_id, 'database_valid':rec.database_valid,
                           'native_phase':item['phase'], 'task_context_observed':task,
                           'encoding_context_observed':encoding,
                           'scope':'observed_task_recording' if task else 'encoding_context_only' if encoding else 'participant_phase_context_only',
                           'creation_date':date, 'recovered_samples':rec.samples,
                           'gaze_path':rec.parquet.relative_to(self.root).as_posix()})
        return result
