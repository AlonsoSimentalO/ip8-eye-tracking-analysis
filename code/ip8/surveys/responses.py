"""Lossless positional normalization of two-header SurveyMonkey CSV exports."""
from collections import defaultdict
from datetime import datetime
import csv
import hashlib
import io
import re
import unicodedata


def csv_export(data):
    try: text = data.decode('utf-8-sig'); encoding = 'utf-8-sig'
    except UnicodeDecodeError: text = data.decode('cp1252'); encoding = 'cp1252'
    rows = list(csv.reader(io.StringIO(text, newline='')))
    if len(rows) < 2 or len(rows[0]) < 10:
        raise ValueError('Expected metadata plus two positional header rows')
    if rows[0][0].lower().replace(' ', '_') != 'respondent_id' or rows[1][0].strip():
        raise ValueError('Unsupported SurveyMonkey header structure')
    width = len(rows[0])
    if len(rows[1]) != width or any(len(r) != width for r in rows[2:]):
        raise ValueError('CSV row width mismatch; refusing silent padding/truncation')
    if any(not r[0].strip() for r in rows[2:]):
        raise ValueError('Response row has no source respondent ID')
    return rows[0], rows[1], rows[2:], encoding


def canonical_code(study, source):
    value = unicodedata.normalize('NFKC', source).strip().upper()
    if study == 'ismini':
        match = re.fullmatch(r'([YO])[\s._-]*0*(\d{1,2})(?:[\s._-]+\d+(?:[\s._-]+[AB])?)?', value)
        return match[1]+f'{int(match[2]):02d}' if match else None
    if study == 'tobias':
        match = re.fullmatch(r'(VS|PS)[\s._-]*0*(\d{1,2})', value)
        return match[1]+f'{int(match[2]):02d}' if match else None
    return source.strip() or None


def parse_date(value):
    if not value.strip(): return None
    for fmt in ['%m/%d/%Y %I:%M:%S %p', '%m/%d/%Y %H:%M:%S',
                '%m/%d/%Y %I:%M %p', '%m/%d/%Y %H:%M', '%Y-%m-%d %H:%M:%S']:
        try: return datetime.strptime(value.strip(), fmt)
        except ValueError: pass
    return None


def profile(study, folder):
    """Describe source semantics without scoring or translating response values."""
    language = 'DE' if folder.endswith('_DE') or folder == 'FRS-German' else 'EN'
    result = {'study':study, 'survey_folder':folder, 'language':language,
              'source_project':'', 'condition':'', 'route':'', 'phase':'unspecified',
              'family':'unclassified', 'activity':'', 'timed':False}
    if study == 'ismini':
        base = folder.removesuffix('_DE').removesuffix('_EN')
        route = re.fullmatch(r'P([12])([AMR])', base)
        if route:
            result.update(family='route_'+base, route='P'+route[1], condition=route[2], phase='initial', activity=base)
        elif base == 'IL_Mental-Rotation-Test': result.update(family='MRT', phase='1W', timed=True)
        elif base == 'Visuospatial_Memory': result.update(family='VSM', phase='1W', timed=True)
        elif base.startswith('Demographic_Pre-questionnaire'):
            result.update(family='demographics_followup' if '1W' in base else 'demographics_initial', phase='1W' if '1W' in base else 'initial')
        elif base == 'Overall_Final-Questions-1W': result.update(family='recall_followup', phase='1W')
        elif base == 'Overall_Final-Questions': result.update(family='final_initial', phase='Part2')
        elif base.startswith('FRS-'):
            result.update(family='spatial_strategies', language='DE' if base.endswith('German') else 'EN')
        elif base == 'Preference_post-questionnaire': result.update(family='preferences')
    elif study == 'tobias':
        result.update(language='DE', phase='single_visit')
        match = re.fullmatch(r'TC_(Q1[AB])_(RC|RnC|AC|AnC)_(PS|vS)', folder)
        if match:
            result.update(family=match[1], condition=match[2], activity=match[1]+'_'+match[2], source_project=match[3].upper())
        else:
            match = re.fullmatch(r'TC_(pre|post|VSM)_(PS|vS)', folder)
            if match: result.update(family={'pre':'demographics_initial','post':'preferences','VSM':'VSM'}[match[1]], source_project=match[2].upper(), timed=match[1]=='VSM')
    elif 'Visuospatial-Memory-Test' in folder:
        result.update(family='VSM', phase='pretest', timed=True)
    else: result.update(family='definition_only')
    return result


def field_dictionary(survey_key, header, subheader):
    result = []; question = ''; parent = None
    for index, (heading, option) in enumerate(zip(header, subheader)):
        if heading:
            question = heading; parent = index
        result.append({'survey_key':survey_key, 'field_id':f'{survey_key}:C{index:03d}',
                       'column_index':index, 'source_heading':heading, 'source_subheading':option,
                       'question_text':question, 'question_group':f'{survey_key}:Q{parent:03d}',
                       'role':'source_metadata' if index<9 else 'response',
                       'value_policy':'source string, including empty string; no scoring or ordinal recoding'})
    return result


def participant_column(header):
    found = [i for i,h in enumerate(header) if re.search(r'participant|ID\s+Teilnehmer|Teilnehmernummer|Subject_ID', h, re.I)]
    if len(found) != 1: raise ValueError('Participant field is not unambiguous')
    return found[0]


def support_columns(info, header, pid):
    family = info['family']
    if family == 'MRT':
        if len(header)!=90: raise ValueError('Unexpected MRT layout')
        return [list(range(i,i+4)) for i in range(10,90,4)]
    if family == 'VSM':
        if len(header)!=37: raise ValueError('Unexpected VSM layout')
        return [[i] for i in range(13,37)]
    if family.startswith('route_'):
        if len(header)!=43: raise ValueError('Unexpected initial-route layout')
        return [[i] for i in [*range(12,18), *range(26,39,2),40]]
    if family == 'recall_followup':
        if len(header)!=97: raise ValueError('Unexpected delayed layout')
        return [[i] for i in [*range(13,25), *range(25,49,2), *range(49,97,2)]]
    if family == 'Q1A': return [[i] for i in [10,12,14,16,18,20,22]]
    if family == 'Q1B': return [[i] for i in range(10,16)]
    # Optional/matrix fields: counts are descriptive, never completion criteria.
    return [[i] for i in range(9,len(header)) if i!=pid]


def content_hash(values):
    import json
    return hashlib.sha256(json.dumps(values, ensure_ascii=False, separators=(',',':')).encode('utf-8')).hexdigest()
