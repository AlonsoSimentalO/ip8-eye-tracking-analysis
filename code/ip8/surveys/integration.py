"""Versioned organization, audits and linkage; no behavioral scoring."""
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json
import re
import pyarrow as pa
import pyarrow.parquet as pq
from ip8.io.tables import load_json, read_csv, write_json, write_csv
from ip8.provenance.store import fingerprint, sha256
from .sources import choose_members, copy_member, file_guard, verify_guard
from .responses import (csv_export, profile, field_dictionary, participant_column,
                        support_columns, parse_date, content_hash)
from .linkage import Cohort


def table(path, rows, empty_fields=()):
    """Always materialize empty audit outputs with a usable schema."""
    path = Path(path)
    if rows:
        keys = list(dict.fromkeys(k for row in rows for k in row))
        data = pa.Table.from_pylist([{k:r.get(k) for k in keys} for r in rows])
    else:
        data = pa.table({k:pa.array([], type=pa.string()) for k in empty_fields})
    pq.write_table(data, path.with_suffix('.parquet'), compression='zstd', write_page_checksum=True)
    if rows: write_csv(path.with_suffix('.csv'), rows)
    else:
        import csv
        with path.with_suffix('.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            csv.writer(stream).writerow(empty_fields)


def immutable_text(path, value):
    path = Path(path)
    if path.exists():
        if path.read_text(encoding='utf-8') != value: raise ValueError('Existing source index differs; refusing overwrite')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x',encoding='utf-8',newline='\n') as stream: stream.write(value)


def variant_audit(archive, member, canonical_rows):
    """Check alternate CSV identifiers without pretending encodings are equal."""
    parent = member.rsplit('/',1)[0]+'/'
    names = [n for n in archive.namelist() if n.startswith(parent) and n.endswith('.csv') and 'expanded' in n]
    result = []
    for name in names:
        h,s,rows,enc = csv_export(archive.read(name))
        expected = Counter(r[0] for r in canonical_rows)
        same = Counter(r[0] for r in rows)==expected
        result.append({'zip_member':name, 'rows':len(rows), 'columns':len(h),
                       'respondent_multiset_matches':same,
                       'sha256':hashlib.sha256(archive.read(name)).hexdigest(),
                       'policy':'Alternative numeric/expanded encoding retained in ZIP; not a second response dataset.'})
        if not same: raise ValueError('Expanded and condensed respondent coverage differs; review source selection')
    return result


def integrate_study(root, out, archive, archive_info, name, config):
    cohort = Cohort(root,name,config)
    consumed = {p: fingerprint(p) for p in sorted(cohort.inputs)}
    target = out/name; target.mkdir()
    reports = target/'reports'; reports.mkdir()
    processed = target/'processed'; processed.mkdir()
    raw = cohort.base/'survey_data/raw'/archive_info['raw_release']
    raw.mkdir(parents=True,exist_ok=True)
    entries = choose_members(archive,config['archive_prefixes'])
    for row in entries:
        if row['retain']:
            path, digest, action = copy_member(archive,row,raw)
            row.update(raw_path=path.relative_to(root).as_posix(), sha256=digest, action=action)
    raw_index = {'version':archive_info['version'], 'archive_path':archive_info['path'],
                 'archive_sha256':archive_info['sha256'], 'study':name, 'members':[
                     {k:v for k,v in r.items() if k!='action'} for r in entries]}
    immutable_text(raw/'source_manifest.json',json.dumps(raw_index,ensure_ascii=False,indent=2)+'\n')
    immutable_text(raw/'README.md',f'# {name.title()} SurveyMonkey source release\n\n'
        'Selected labeled response CSVs, questionnaire definitions and individual-response PDFs. '
        'The original archive remains unchanged. Alternative encodings and aggregate exports remain inventoried there; '
        'they are not additional participants or verified score keys. Files are byte-preserved and checked by SHA-256.\n\n'
        '**Restricted research sources:** files can contain IP addresses, contact metadata and free text. '
        'Do not publish this directory. Normalized responses may also contain sensitive free text.\n\n'
        'Operational command and versioned results: see `docs/surveys/README.md` and each run under `runs/`. '
        'No submission-selection or scoring policy is imposed by copying sources.\n')
    immutable_text(cohort.base/'survey_data/README.md',f'# {name.title()} SurveyMonkey materials\n\n'
        'Sources: [raw/archive_2021_v1](raw/archive_2021_v1/README.md). '
        'Processed tables, reports, dictionaries and manifests are versioned under the study subdirectory '
        'of each `runs/*survey-integrate*/` execution. See `docs/surveys/README.md` for the operational entry point.\n')
    write_json(target/'source_manifest.json',{'source_release':raw.relative_to(root).as_posix(), **raw_index})
    write_json(target/'inputs.json',{'study_catalog':cohort.study.catalog(),
                                   'files':{p.relative_to(root).as_posix():v for p,v in consumed.items()}})

    responses=[]; cells=[]; dictionaries=[]; surveys=[]; links=[]; issues=[]; equivalents=[]
    source_values={}; response_count=0
    csvs=[r for r in entries if r['retain'] and r['zip_member'].endswith('.csv')]
    folders=sorted({r['survey_folder'] for r in entries} | {
        n.split('/')[2] for n in archive.namelist()
        if any(n.startswith(prefix) for prefix in config['archive_prefixes']) and len(n.split('/'))>=4})
    for folder in folders:
        local=[r for r in entries if r['survey_folder']==folder]
        if not any(r in csvs for r in local):
            surveys.append({**profile(name,folder), 'survey_key':name+':'+folder, 'response_rows':0,
                            'availability':'definition_only' if any(r['retain'] for r in local) else 'no_retained_definition_or_responses'})
    for source in sorted(csvs,key=lambda r:r['zip_member']):
        member=source['zip_member']; folder=source['survey_folder']; info=profile(name,folder)
        survey_key=name+':'+folder
        data=(root/source['raw_path']).read_bytes()
        header,sub,body,encoding=csv_export(data)
        pid=participant_column(header); fields=field_dictionary(survey_key,header,sub)
        dictionaries.extend(fields); groups=support_columns(info,header,pid)
        alternatives=variant_audit(archive,member,body); equivalents.extend(alternatives)
        definitions=[r['raw_path'] for r in entries if r['survey_folder']==folder and r['retain'] and r['zip_member'].endswith('_design.pdf')]
        individual=[r['raw_path'] for r in entries if r['survey_folder']==folder and r['retain'] and '/individual_responses/' in r['zip_member']]
        surveys.append({**info,'survey_key':survey_key, 'response_rows':len(body),'columns':len(header),
                        'version_evidence':'2021 archive snapshot; immutable administration version not established by folder name',
                        'encoding':encoding, 'availability':'individual_responses', 'source_member':member,
                        'source_path':source['raw_path'],'source_sha256':source['sha256'],
                        'definition_paths':';'.join(definitions),'individual_pdf_paths':';'.join(individual),
                        'audited_item_groups':len(groups), 'status_policy':'CSV has no reliable completion field; retain individual PDF. Timed omissions are expected, not automatic failures.'})
        seen=Counter()
        for ordinal, values in enumerate(body,3):
            response_count+=1
            alias=f'{name[:2].upper()}-SM-{response_count:05d}'
            key=name+':SM:'+hashlib.sha256((source['sha256']+'|'+str(ordinal)+'|'+values[0]).encode()).hexdigest()[:24]
            seen[values[0]]+=1
            person,person_code,method=cohort.person(values[pid],info)
            start=parse_date(values[2]);end=parse_date(values[3])
            support=sum(any(values[j].strip() for j in group) for group in groups)
            actual_links=cohort.recording_links(person_code,info) if person else []
            prior=cohort.legacy.get(values[0]) if name=='rebecca' and info['family']=='VSM' else None
            if prior and values[9:]!=prior['values']:
                issues.append({'response_alias':alias,'response_key':key,'survey_key':survey_key,'issue':'legacy_response_changed','detail':'Same respondent ID has changed substantive values; retained as a new version.'})
                prior=None
            record={**info,'survey_key':survey_key,'response_key':key,'response_alias':alias,
                    'source_respondent_id':values[0],'source_collector_id':values[1],
                    'source_member':member,'source_path':source['raw_path'],'source_sha256':source['sha256'],
                    'source_csv_record_ordinal':ordinal,'source_participant_value':values[pid],
                    'participant_field_id':fields[pid]['field_id'],
                    'candidate_person_key':person['person_key'] if person else '',
                    'person_alias':person['person_alias'] if person else '',
                    'candidate_code':person_code or '', 'role':person['role'] if person else 'unclassified',
                    'identifier_match_method':method,
                    'human_identity_policy':'source-code correspondence; physical identity not independently verified',
                    'person_mapping_confidence':'inferred cross-registration identity' if name=='ismini' and person else 'source-code linkage, not verified physical identity' if person else 'unresolved',
                    'start_date_source':values[2],'end_date_source':values[3],
                    'start_local_iso':start.isoformat() if start else '', 'end_local_iso':end.isoformat() if end else '',
                    'timezone_status':'unknown; no UTC conversion',
                    'audited_item_groups':len(groups),'groups_with_nonblank_response':support,
                    'blank_audited_groups':len(groups)-support,
                    'has_any_audited_response':support>0,
                    'all_audited_groups_nonblank':support==len(groups),
                    'completion_status':'not_inferred_from_nonblank_items',
                    'submission_selection_status':'unselected_all_versions_retained',
                    'recording_candidate_count':len(actual_links),
                    'normalization_action':'reference_existing' if prior else 'new_normalized_cells',
                    'legacy_response_alias':prior['response_alias'] if prior else '',
                    'legacy_response_table':prior['path'] if prior else '',
                    'response_content_sha256':content_hash([v for i,v in enumerate(values) if i>=9 and i!=pid])}
            responses.append(record); source_values[key]=(values,fields,pid)
            if not prior:
                for i in range(9,len(values)):
                    cells.append({'response_key':key,'survey_key':survey_key,'field_id':fields[i]['field_id'],
                                  'column_index':i,'value_source':values[i],'source_blank':values[i]=='',
                                  'source_whitespace_only':bool(values[i]) and not values[i].strip()})
            for candidate in actual_links:
                date=candidate.pop('creation_date')
                gap=(start.date()-date.date()).days if start and date else None
                links.append({'response_key':key,'response_alias':alias,'candidate_person_key':record['candidate_person_key'],
                              'survey_key':survey_key,'condition':info['condition'],'route':info['route'],
                              'source_phase':info['phase'], **candidate,
                              'calendar_day_difference':gap,
                              'date_consistency':'same_day' if gap==0 else 'within_one_day' if gap is not None and abs(gap)<=1 else 'different_day' if gap is not None else 'unavailable',
                              'date_policy':'diagnostic only; timezone unknown; no submission selected',
                              'recording_link_confidence':'native links exact downstream of documented person/context match'})
            if not person: issues.append({'response_alias':alias,'response_key':key,'survey_key':survey_key,'issue':'unmatched_identifier','detail':'No supported cohort match; no fuzzy correction or test/pilot classification applied.'})
            elif not actual_links: issues.append({'response_alias':alias,'response_key':key,'survey_key':survey_key,'issue':'no_recorded_context','detail':'Participant matches; no directly mapped eligible recording context. Response retained.'})
            if support<len(groups): issues.append({'response_alias':alias,'response_key':key,'survey_key':survey_key,'issue':'blank_response_groups','detail':f'{len(groups)-support} of {len(groups)} audited groups blank; not an exclusion or failed-completion judgment.'})
            if not start or (values[3].strip() and not end): issues.append({'response_alias':alias,'response_key':key,'survey_key':survey_key,'issue':'date_parse_unresolved','detail':'Raw date strings preserved.'})
            if start and end and end<start: issues.append({'response_alias':alias,'response_key':key,'survey_key':survey_key,'issue':'end_precedes_start','detail':'Source chronology requires review; no repair applied.'})
            if person and name=='ismini' and info['family']=='demographics_followup':
                age_idx=next((i for i,h in enumerate(header) if h.strip().lower() in ['age:','alter:']),None)
                if age_idx is not None:
                    age=values[age_idx].strip(); limits=config['published_age_ranges'][person['group']]
                    if not age.isdigit() or not limits[0]<=int(age)<=limits[1]:
                        issues.append({'response_alias':alias,'response_key':key,'survey_key':survey_key,
                                       'issue':'age_requires_review','detail':'Missing/noninteger age or outside the thesis group range; original value retained only in restricted response data.'})
        if any(v>1 for v in seen.values()):
            issues.append({'survey_key':survey_key,'issue':'repeated_source_respondent_id','detail':'Multiple source records share an ID; row ordinal keeps them distinct.'})

    duplicates=[]; conflicts=[]; buckets=defaultdict(list)
    for r in responses:
        identity=r['candidate_person_key'] or 'source:'+r['source_participant_value']
        buckets[(r['survey_key'],identity)].append(r)
    for (survey,person),rr in buckets.items():
        if len(rr)<2:continue
        group_id='DUP-'+hashlib.sha256((survey+'|'+person).encode()).hexdigest()[:12]
        aliases=';'.join(r['response_alias'] for r in rr)
        kind='identical_response_content' if len({r['response_content_sha256'] for r in rr})==1 else 'differing_response_content'
        for r in rr:
            duplicates.append({'duplicate_group':group_id,'survey_key':survey,'family':r['family'],'person_alias':r['person_alias'],
                               'response_alias':r['response_alias'],'response_key':r['response_key'],
                               'group_submissions':len(rr),'group_content':kind,
                               'interpretation':'repeat may be intentional; not automatically an accidental duplicate',
                               'selection':'none'})
        positions={i for r in rr for i in range(9,len(source_values[r['response_key']][0])) if i!=source_values[r['response_key']][2]}
        for i in sorted(positions):
            vals={source_values[r['response_key']][0][i] for r in rr}
            if len(vals)>1:
                conflicts.append({'duplicate_group':group_id,'survey_key':survey,'person_alias':rr[0]['person_alias'],
                                  'field_id':source_values[rr[0]['response_key']][1][i]['field_id'],
                                  'response_aliases':aliases,'distinct_values':len(vals),
                                  'interpretation':'Different values are not necessarily contradictory: intended repeated measures remain possible.',
                                  'detail':'Values remain in restricted response data; no preferred submission chosen.'})
    # Cross-language duplicate submissions require the same care as within-file repeats.
    family_buckets=defaultdict(list)
    for r in responses:
        if r['candidate_person_key']:family_buckets[(r['family'],r['condition'],r['candidate_person_key'])].append(r)
    for (family,condition,person),rr in family_buckets.items():
        if len({r['survey_key'] for r in rr})>1:
            issues.append({'person_alias':rr[0]['person_alias'],'issue':'cross_form_repeat','detail':f'{family}/{condition}: matching person has submissions in multiple forms/languages; retain all.'})
    by_response=defaultdict(list)
    for link in links:by_response[link['response_key']].append(link)
    date_audit=[]
    for r in responses:
        ll=by_response[r['response_key']]
        distances=[abs(x['calendar_day_difference']) for x in ll if x['calendar_day_difference'] is not None]
        scope_known=r['phase']!='unspecified'
        date_audit.append({'response_alias':r['response_alias'],'response_key':r['response_key'],
                           'person_alias':r['person_alias'],'survey_key':r['survey_key'],
                           'phase':r['phase'],'recording_candidates':len(ll),
                           'minimum_absolute_calendar_days':min(distances) if distances else None,
                           'status':'different_day_review' if distances and min(distances)>1 and scope_known else 'date_diagnostic_only' if not scope_known else 'consistent_within_one_day' if distances else 'no_recorded_date_context'})

    coverage=[]; families=sorted({(r['family'],r['condition']) for r in responses})
    for code,person in sorted(cohort.people.items()):
        for family,condition in families:
            rr=[r for r in responses if r['candidate_person_key']==person['person_key'] and r['family']==family and r['condition']==condition]
            coverage.append({**person,'family':family,'condition':condition,'submissions':len(rr),
                             'has_source_response':bool(rr),'has_any_audited_response':any(r['has_any_audited_response'] for r in rr),
                             'max_groups_with_response':max((r['groups_with_nonblank_response'] for r in rr),default=0),
                             'has_recording_context':any(r['recording_candidate_count'] for r in rr),
                             'response_aliases':';'.join(r['response_alias'] for r in rr),
                             'version_policy':'all retained; no preferred response'})
    participant_links=[{k:r[k] for k in ['response_key','response_alias','survey_key','candidate_person_key','person_alias','candidate_code','role','identifier_match_method','person_mapping_confidence','human_identity_policy','submission_selection_status']} for r in responses]
    table(processed/'responses',responses)
    table(processed/'response_values',cells,('response_key','field_id','value_source'))
    table(processed/'fields',dictionaries)
    table(processed/'questionnaires',surveys)
    table(processed/'participant_links',participant_links)
    table(processed/'recording_links',links,('response_key','recording_key'))
    table(reports/'participant_measure_coverage',coverage)
    wide=[]
    for person_key in sorted({r['person_key'] for r in coverage}):
        local=[r for r in coverage if r['person_key']==person_key]
        row={k:local[0][k] for k in ['person_key','person_alias','source_code','role','group']}
        for r in local:
            label=r['family']+('_'+r['condition'] if r['condition'] else '')
            row[label+'_submissions']=r['submissions']
            row[label+'_has_any_response']=r['has_any_audited_response']
            row[label+'_has_recording_context']=r['has_recording_context']
        wide.append(row)
    table(reports/'participant_coverage_wide',wide)
    table(reports/'duplicates',duplicates,('duplicate_group','response_alias'))
    table(reports/'contradictions',conflicts,('duplicate_group','field_id'))
    table(reports/'issues',issues,('response_alias','issue','detail'))
    table(reports/'date_consistency',date_audit)
    write_json(reports/'alternative_export_checks.json',equivalents)
    write_json(reports/'cohort_sources.json',{'identity':config['identity'],'task_context':config.get('task_context'),
                                           'recordings':config.get('recordings'),'notes':config['notes']})
    primary={p['person_key'] for p in cohort.people.values() if p['role']=='primary'}
    family_summary=[]
    for family,condition in families:
        rr=[r for r in responses if r['family']==family and r['condition']==condition]
        family_summary.append({'family':family,'condition':condition,'source_submissions':len(rr),
                               'primary_people_with_response':len({r['candidate_person_key'] for r in rr if r['candidate_person_key'] in primary}),
                               'primary_people_with_any_audited_response':len({r['candidate_person_key'] for r in rr if r['candidate_person_key'] in primary and r['has_any_audited_response']}),
                               'auxiliary_submissions':sum(r['role']=='auxiliary' for r in rr),
                               'unclassified_submissions':sum(r['role']=='unclassified' for r in rr)})
    readiness=[]
    for r in family_summary:
        family=r['family']
        requirement=(
            'Verify the 20-item key, partial-selection scoring and timed omissions.' if family=='MRT' else
            'Verify the 24-item key and formula; Ismini bilingual penalty wording differs.' if family=='VSM' else
            'Verify target/foil identities, intersection order, correct options and confidence coding.' if family.startswith('route_') else
            'Verify archived delayed item identities and the 24-versus-42 intersection discrepancy.' if family=='recall_followup' else
            'Verify route/turn/ordering keys, distractor penalty and question versions.' if family=='Q1A' else
            'Verify six original/foil identities and answer coding per condition.' if family=='Q1B' else
            'Verify statement/subscale and reverse-coding definitions; self-report is not objective ability.' if family=='spatial_strategies' else
            'Review submission intent, duplicates, source coding and chronology; no test total is implied.'
        )
        readiness.append({**r,'answer_key_status':'not_verified_in_this_stage','score_status':'not_calculated',
                          'submission_policy':'all versions retained; no preferred response',
                          'next_requirement':requirement})
    table(reports/'scoring_readiness',readiness)
    summary={'study':name,'source_files_retained':sum(r['retain'] for r in entries),'source_bytes_retained':sum(r['bytes'] for r in entries if r['retain']),
             'source_submissions':len(responses),'normalized_cell_rows':len(cells),
             'legacy_responses_referenced':sum(r['normalization_action']=='reference_existing' for r in responses),
             'primary_people_expected':len(primary),'primary_people_with_any_source_response':len({r['candidate_person_key'] for r in responses if r['candidate_person_key'] in primary}),
             'recording_link_rows':len(links),'duplicate_groups':len({r['duplicate_group'] for r in duplicates}),
             'repeat_groups_by_family':{family:len({r['duplicate_group'] for r in duplicates if r['family']==family}) for family in sorted({r['family'] for r in duplicates})},
             'contradictory_fields':len(conflicts),'issue_counts':dict(Counter(r['issue'] for r in issues)),
             'date_review_submissions':sum(r['status']=='different_day_review' for r in date_audit),
             'family_coverage':family_summary,'score_status':'not calculated; answer keys and policies remain unresolved'}
    write_json(target/'summary.json',summary)
    _validate(target,responses,cells,dictionaries,links,source_values,cohort)
    _reports(root,target,summary,config,responses,links,coverage,duplicates,issues)
    for p,old in consumed.items():
        if fingerprint(p)!=old:raise ValueError('Consumed historical input changed during integration')
    return summary


def _validate(target,responses,cells,fields,links,source_values,cohort):
    keys={r['response_key'] for r in responses};field_keys={f['field_id'] for f in fields}
    if len(keys)!=len(responses) or len(field_keys)!=len(fields):raise ValueError('Nonunique normalized keys')
    grouped=defaultdict(dict)
    for c in cells:
        if c['response_key'] not in keys or c['field_id'] not in field_keys:raise ValueError('Orphan response cell')
        grouped[c['response_key']][c['column_index']]=c['value_source']
    for r in responses:
        values,ff,pid=source_values[r['response_key']]
        if r['normalization_action']=='new_normalized_cells':
            if [grouped[r['response_key']][i] for i in range(9,len(values))]!=values[9:]:raise ValueError('Response value roundtrip failed')
        elif r['source_respondent_id'] not in cohort.legacy:raise ValueError('Unresolved legacy reference')
    counts=Counter(x['response_key'] for x in links)
    if any(counts[r['response_key']]!=r['recording_candidate_count'] for r in responses):raise ValueError('Recording linkage count mismatch')
    if any(x['response_key'] not in keys for x in links):raise ValueError('Orphan recording link')
    # Read the written outputs, not just their in-memory originals.
    response_back=pq.read_table(target/'processed/responses.parquet').to_pylist()
    cells_back=pq.read_table(target/'processed/response_values.parquet').to_pylist()
    if response_back!=responses or cells_back!=cells:raise ValueError('Parquet roundtrip mismatch')
    csv_cells=read_csv(target/'processed/response_values.csv')
    if len(csv_cells)!=len(cells) or any(a['value_source']!=b['value_source'] for a,b in zip(csv_cells,cells)):
        raise ValueError('CSV response-string roundtrip mismatch')
    write_json(target/'reports/validation.json',{'passed':True,'response_rows':len(responses),
        'cell_rows':len(cells),'response_keys_unique':True,'field_keys_unique':True,
        'native_precision_policy':'No gaze samples opened or changed by integration',
        'source_response_strings_roundtrip':True,'parquet_roundtrip':True,'csv_response_value_roundtrip':True,
        'source_metadata_privacy':'IP/email/name/custom columns remain only in raw sources; response free text remains restricted.',
        'legacy_reference_validation':'Rebecca old source and published answer columns reconciled before referencing.',
        'recording_links_resolve_to_existing_manifest':True,'submission_selection_applied':False,'scores_calculated':False})


def _reports(root,target,summary,config,responses,links,coverage,duplicates,issues):
    reports=target/'reports';name=summary['study']
    lines=[f'# {name.title()} SurveyMonkey integration', '', 'Date: 2026-11-11', '',
           '## What was done, in order', '',
           '1. Selected source CSVs, questionnaire definitions and individual PDFs from the unchanged ZIP.',
           '2. Preserved source bytes under the study raw release; inventoried omitted alternative/aggregate exports.',
           '3. Normalized positional headers and raw response strings; referenced identical Rebecca legacy answers.',
           '4. Reused published person, recording and task sidecars; retained every submission and uncertainty.',
           '5. Audited response support, repeats, conflicts and calendar-date consistency; validated roundtrips and provenance.', '',
           '## Coverage', '', '| Measure | Condition | Primary people with source response | With any audited answer |',
           '|---|---|---:|---:|']
    for r in summary['family_coverage']:
        lines.append(f"| {r['family']} | {r['condition']} | {r['primary_people_with_response']} | {r['primary_people_with_any_audited_response']} |")
    lines += ['',f"Primary cohort denominator: {summary['primary_people_expected']}. Counts are people, not submissions, recordings or completed/scored tests.", '',
              '## Unresolved decisions', '', *['- '+n for n in config['notes']],
              '- Every submission remains unselected. Repeats can be intentional, especially preference forms; no last-row or nearest-date preference is applied.',
              '- Dates have unknown timezone. A same-day match corroborates context but does not prove identity; a different day is not an exclusion.',
              '- Nonblank answers include explicit uncertainty and wrong answers. Blank timed-test items are not automatically failed records.',
              '- Different repeated values, especially preference changes, are not automatically errors. The repeat ledger and conflicting-field ledger deliberately do not decide intent.',
              '- Primary versus auxiliary status is inherited from study-code policy, not inferred from the outcome values.', '',
              '## Evidence and outputs', '',
              '- [Source manifest](../source_manifest.json), [consumed metadata hashes](../inputs.json), [summary](../summary.json).',
              '- [Response index](../processed/responses.csv), [positional field dictionary](../processed/fields.csv), [questionnaire inventory](../processed/questionnaires.csv).',
              '- [Participant links](../processed/participant_links.csv), [recording links](../processed/recording_links.csv), [long coverage](participant_measure_coverage.csv), [compact participant coverage](participant_coverage_wide.csv).',
              '- [Repeat interpretation](REPEAT_REVIEW.md), [repeated submissions](duplicates.csv), [conflicting fields](contradictions.csv), [response issues](issues.csv), [date diagnostics](date_consistency.csv).',
              '- [Validation](validation.json), [alternative-export checks](alternative_export_checks.json), [participant walkthroughs](walkthroughs.md).', '',
              '- [Measure-by-measure scoring readiness](scoring_readiness.csv): response coverage is separate from verified keys and submission policies.', '',
              '## Scientific boundary', '',
              'No MRT/VSM totals, correct route answers, gaze features, exclusions, modeling or research-question changes are introduced. '
              'Questionnaire versions and native condition meanings are retained. The next stage requires explicit scoring specifications and resolution policies.', '',
              '**Restricted:** source and processed response files can contain sensitive free text and source identifiers. '
              'Reports deliberately omit individual response values and calendar dates.']
    (reports/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (reports/'REPEAT_REVIEW.md').write_text('# Repeated submissions and unresolved changes\n\n'
        'These are repeated response groups, not a count of confirmed mistakes. Preference forms may represent intended before/after measurements. '
        'MRT/VSM and demographic repeats need explicit review; no latest, longest or best-performing response was chosen.\n\n'
        '| Family | Repeated groups |\n|---|---:|\n'+''.join(f'| {f} | {n} |\n' for f,n in summary['repeat_groups_by_family'].items())+
        '\nSource response IDs and rows are in the response index. Differing field identifiers are in contradictions.csv; original values remain in restricted response data. '
        'Date discrepancies are recorded separately and do not resolve a repeat.\n',encoding='utf-8')
    _walkthroughs(root,target,responses,links,coverage,duplicates,issues)
    (target/'DATA_DICTIONARY.md').write_text('''# Survey integration data dictionary

All tables have CSV and Parquet representations. Source response strings remain unscored and untranslated.

| Table | Unit / keys | Interpretation |
|---|---|---|
| questionnaires | survey_key | Source folder, language, family, phase, source-project and original files. Definitions alone do not create responses. |
| fields | field_id; survey_key + zero-based column_index | Original heading, original subheading, inherited question text and positional question group. Repeated/blank headings never collapse fields. |
| responses | response_key | One original submission. source_csv_record_ordinal counts CSV records including the two header records, not physical text lines. Source respondent IDs retained as strings. |
| response_values | response_key + column_index | One original response cell including empty strings. Metadata columns 0-8 are not copied here. Identical Rebecca legacy values are referenced instead. |
| participant_links | response_key | Candidate person, exact/normalized identifier evidence, role and human-identity qualification. Unknown IDs are retained and not fuzzy matched. |
| recording_links | response_key + recording_key | One supported candidate recording context. Observed questionnaire capture, encoding-only context and person/phase co-occurrence are distinct. Multiple rows are not selected attempts. |
| participant_measure_coverage | person_key + family + condition | Counts all submissions and any nonblank audited response support. Zero does not establish the original task was never administered. |
| duplicates | duplicate_group + response_key | Within-form repeated submissions, including identical answers. Intentional repetitions remain possible. |
| contradictions | duplicate_group + field_id | Differing values across a repeated group; no sensitive values printed. |
| date_consistency | response_key | Minimum absolute calendar-day difference among supported recording candidates. Context only, not a linkage selection rule or reaction time. |
| issues | response_key / person_alias where applicable | Explicit unresolved identifiers, blank groups, context gaps, age and source chronology concerns. |

`audited_item_groups` counts defined response groups, not correct answers or final completion. MRT groups contain four selection columns; VSM audits the 24 test fields separately from training. Initial route audits six recognition, seven turn and one route-choice field. Follow-up audits the actual 12 recognition, 12 start/end and 24 intersection fields, without assigning undocumented stimulus identities. Demographic/optional fields use descriptive cell support, not a completion requirement.

`candidate_person_key` is study-qualified. Ismini human identity across registrations remains inferred. Tobias PS/VS project namespaces are never merged. Rebecca retains the published EVE/native code mapping. `submission_selection_status` is always unselected in this release. Scores and model labels are intentionally absent.

No global variable equivalence is asserted across languages or studies. Empty response strings remain empty, not numeric zero. IP/contact/custom metadata stay in the byte-preserved raw CSV/PDF; free-text response cells can still be sensitive. Source hashes and dictionary positions permit return to the original values.
''',encoding='utf-8')


def _walkthroughs(root,target,responses,links,coverage,duplicates,issues):
    reports=target/'reports';name=target.name
    by_person=defaultdict(list)
    for r in responses:
        if r['role']=='primary':by_person[r['candidate_person_key']].append(r)
    repeated={d['response_key'] for d in duplicates}
    def substantive_repeat(person):
        return any(r['response_key'] in repeated and r['family']!='preferences' for r in by_person[person])
    ranked=sorted(by_person,key=lambda p:(substantive_repeat(p),-len({r['family'] for r in by_person[p]}),p))
    ordinary=ranked[0] if ranked else None
    exception_order=sorted((p for p in ranked if p!=ordinary),key=lambda p:(
        not substantive_repeat(p),
        not any(r['recording_candidate_count']>1 and r['phase']!='unspecified' for r in by_person[p]),
        not any(r['recording_candidate_count']==0 for r in by_person[p]),p))
    exceptional=next((p for p in exception_order if any(r['response_key'] in repeated or r['recording_candidate_count']!=1 or not r['all_audited_groups_nonblank'] for r in by_person[p])),None)
    selected=[('ordinary',ordinary),('exception',exceptional)]
    walk=[];text=['# Source-to-gaze participant walkthroughs','','Selection is deterministic: broad family coverage without non-preference repeats first; substantive repeats, ambiguous recording candidates and missing contexts are prioritized for the exceptional case. Optional blanks are a fallback, not evidence of a failed participant. No outcomes or scores select cases.','']
    for role,person in selected:
        if not person:continue
        rr=by_person[person];alias=rr[0]['person_alias']
        text += [f'## {role.title()}: {alias}', '', '| Response alias | Form | Candidate recordings | Link evidence |','|---|---|---:|---|']
        for r in rr:
            local=[l for l in links if l['response_key']==r['response_key']]
            text.append(f"| {r['response_alias']} | {r['survey_folder']} | {len(local)} | {r['identifier_match_method']} |")
            for l in local or [{}]:
                walk.append({'case':role,'person_alias':alias,'response_alias':r['response_alias'],'response_key':r['response_key'],
                             'source_respondent_id':r['source_respondent_id'],'source_member':r['source_member'],
                             'source_csv_record_ordinal':r['source_csv_record_ordinal'],'source_sha256':r['source_sha256'],
                             'source_path':r['source_path'],'person_mapping_confidence':r['person_mapping_confidence'],
                             **{k:l.get(k,'') for k in ['recording_key','native_participant_id','scope','gaze_path']}})
        conditions=[]
        if any(r['response_key'] in repeated for r in rr):conditions.append('repeated submissions retained without selecting one')
        if any(r['recording_candidate_count']>1 for r in rr):conditions.append('multiple recording candidates: context does not select an attempt')
        if any(r['recording_candidate_count']==0 for r in rr):conditions.append('source responses without a directly mapped recording context')
        if any(not r['all_audited_groups_nonblank'] for r in rr):conditions.append('blank/optional/timed response groups; not automatic failure')
        text += ['', 'Case observations: '+('; '.join(conditions) if conditions else 'single recording context and source response support for the listed forms')+'.', '',
                 'Full source row keys, native recording keys and existing Parquet paths are in [walkthrough_links.csv](walkthrough_links.csv). '
                 'No submitted answer values are printed. All submissions remain retained and unselected.', '']
    table(reports/'walkthrough_links',walk,('case','response_key','recording_key'))
    # Select a single linked response per case for a readable precise-key diagram.
    chosen=[]
    for role,person in selected:
        if person:
            rr=by_person[person]
            r=next((r for r in rr if role=='exception' and r['recording_candidate_count']>1),next((r for r in rr if r['recording_candidate_count']),rr[0]))
            chosen.append((role,r))
    dot=['digraph survey { rankdir=LR; node [shape=box,style="rounded,filled",fillcolor="#edf4f7",fontname="Arial"];',
         'zip [label="Original SurveyMonkey ZIP\nSHA-256 in source manifest"];']
    for i,(role,r) in enumerate(chosen):
        def label(s):return json.dumps(s)
        dot += [f's{i} [label={label(r["survey_folder"]+chr(10)+r["response_alias"]+chr(10)+"Source row "+str(r["source_csv_record_ordinal"]))}];',
                f'p{i} [label={label(role+": "+r["person_alias"]+chr(10)+r["person_mapping_confidence"])}];',
                f'zip -> s{i} [label="byte-preserved source"]; s{i} -> p{i} [style=dashed,label="{r["identifier_match_method"]}"];']
        ll=[l for l in links if l['response_key']==r['response_key']]
        for j,l in enumerate(ll):
            dot += [f'r{i}_{j} [label={label(l["recording_alias"]+chr(10)+l["recording_key"]+chr(10)+l["scope"])}];',
                    f'p{i} -> r{i}_{j} [label="published context / native links"];',
                    f'g{i}_{j} [label="Existing gaze Parquet\nExact path: walkthrough_links.csv"]; r{i}_{j} -> g{i}_{j} [label="release manifest"];']
    dot.append('}')
    from ip8.visualization.graphviz import render
    tools=load_json(root/'configs/tools.local.json');tools['browser']=None
    render('\n'.join(dot),reports/'participant_linkage',tools)
    text += ['## Linkage diagram','','![Source-to-participant-to-gaze links](participant_linkage.svg)','',
             'Dashed links concern source-code/person interpretation. Downstream recording/Parquet keys are exact; task capture and mere phase context remain distinct.', '',
             '## Unresolved-case review','','See [issues](issues.csv), [duplicate submissions](duplicates.csv), [contradictory fields](contradictions.csv) and [missing measure coverage](participant_measure_coverage.csv). '
             'Unmatched IDs are retained as unclassified, not reassigned to known people or labeled pilot solely from unusual text.']
    (reports/'walkthroughs.md').write_text('\n'.join(text)+'\n',encoding='utf-8')


def integrate(root, archive_path, names, out):
    root=Path(root).resolve();out=Path(out).resolve();archive_path=Path(archive_path).resolve()
    settings_path=root/'configs/studies/surveymonkey.json';settings=load_json(settings_path)
    before=file_guard(root);write_json(out/'preexisting_file_guard.json',before)
    original=fingerprint(archive_path)
    archive_info={'version':settings['version'],'path':archive_path.relative_to(root).as_posix(),
                  'raw_release':settings['raw_release'],'sha256':original['sha256']}
    write_json(out/'protocol.json',{'settings':settings,'settings_sha256':sha256(settings_path),
                                  'archive':archive_info,'archive_fingerprint_before':original,
                                  'scope':'Organization, positional normalization, audit and candidate linkage only; no scores, selection or gaze features.'})
    summaries=[]
    try:
        with ZipFile(archive_path) as archive:
            for name in names:
                summaries.append(integrate_study(root,out,archive,archive_info,name,settings['studies'][name]))
                print(json.dumps({'study':name,'survey_submissions':summaries[-1]['source_submissions'],'status':'audited'}),flush=True)
        after=fingerprint(archive_path);guard=verify_guard(root,before)
        guard.update(archive_sha256_unchanged=original==after,archive_before=original,archive_after=after,
                     added_study_paths=sorted(set(file_guard(root))-set(before)))
        write_json(out/'preservation_checks.json',guard)
        if not guard['passed'] or original!=after:raise ValueError('Input preservation check failed')
        result={'studies':summaries,'preservation_passed':True,'scores_calculated':False,'submission_selection_applied':False}
        write_json(out/'summary.json',result)
        text=['# SurveyMonkey integration: source organization, audit and linkage','','Date: 2026-11-11','',
              'No behavioral scoring, gaze processing, exclusions or model training. Original ZIP and all pre-existing study/research files are unchanged.','',
              '## What happened, in order','','1. Fingerprinted the archive and snapshotted all pre-existing protected paths.',
              '2. Copied a minimal useful source set by study; inventoried alternative formats and aggregate outputs.',
              '3. Built positional dictionaries, response indexes and raw answer tables without choosing submissions.',
              '4. Reused existing cohort/task/recording evidence and audited dates, repeats, gaps and contradictions.',
              '5. Reconciled response strings, legacy Rebecca answers, written tables and source integrity.','',
              '| Study | Source submissions | Primary people represented | Legacy responses referenced |','|---|---:|---:|---:|']
        for s in summaries:
            text.append(f"| [{s['study'].title()}]({s['study']}/reports/README.md) | {s['source_submissions']} | {s['primary_people_with_any_source_response']}/{s['primary_people_expected']} | {s['legacy_responses_referenced']} |")
        text += ['', '## Global source-to-linkage overview','','![Integration lineage](integration_lineage.svg)','',
                 '## Decisions before scoring','','- Ismini MRT/VSM keys and exact scoring, particularly the bilingual VSM penalty discrepancy.',
                 '- Duplicate submissions and contradictory demographics; no automatic latest/nearest submission policy.',
                 '- Delayed item identities/version (24 intersection fields) and missing initial-final DE source export.',
                 '- Tobias task keys, ordering rules, incomplete AC responses and missing PT/SOT; retain PS as auxiliary.',
                 '- Rebecca VSM key; shared imagery and new definitions do not add participants or establish a common cross-study score.','',
                 '## Reproduction','','```powershell',
                 '.venv/Scripts/python.exe -B -m ip8 survey-integrate --study all --archive SurveyMonkey_Fernando_January2021.zip',
                 '```','','Identical existing raw files are verified and reused; each execution creates a new run. Conflicting existing raw files stop execution.','',
                 '[Protocol](protocol.json), [preservation checks](preservation_checks.json), [machine-readable summary](summary.json).', '',
                 '## Documentation parity','','Protocol/source overview, exact source-to-recording keys, complete and exceptional participant walkthroughs, editable linkage diagrams, coverage and validation are included per study. '
                 'Reconstruction of experimental timelines and behavioral scoring are outside this stage; existing verified timelines remain linked through the source sidecars.']
        from ip8.visualization.graphviz import render
        dot=['digraph overview {rankdir=LR;node [shape=box,style="rounded,filled",fillcolor="#edf4f7",fontname="Arial"];',
             'archive [label="Original ZIP\nSHA-256 unchanged"]; code [label="Shared code/ip8/surveys\nVersioned configuration"];']
        for s in summaries:
            n=s['study'];dot += [f'{n}_raw [label="{n}: selected raw sources\nByte-preserved; no historical replacement"];',
                f'{n}_prior [label="{n}: verified person / task sidecars\nExisting gaze release"];',
                f'{n}_run [label="{n}: versioned run\nResponse index / dictionary / audit / candidate links"];',
                f'archive -> {n}_raw; {n}_raw -> {n}_run; {n}_prior -> {n}_run [label="evidence-qualified joins"]; code -> {n}_run;']
        dot.append('}')
        tools=load_json(root/'configs/tools.local.json');tools['browser']=None
        render('\n'.join(dot),out/'integration_lineage',tools)
        (out/'README.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
        return result
    except Exception:
        write_json(out/'preservation_checks.json',verify_guard(root,before))
        raise
