"""Collect reproducible documentary evidence, without implementing any score."""
from pathlib import Path
import hashlib
import importlib.metadata
import re
from pypdf import PdfReader
from ip8.io.tables import load_json, write_json, write_csv
from ip8.provenance.store import fingerprint
from .sources import file_guard, verify_guard


def page_selection(value):
    result=set()
    for token in value.split(','):
        pieces=token.split('-')
        if len(pieces)==1:result.add(int(pieces[0]))
        elif len(pieces)==2:result.update(range(int(pieces[0]),int(pieces[1])+1))
        else:raise ValueError('Invalid page selection')
    return sorted(result)


def collect(root, out, config_path):
    root=Path(root).resolve();out=Path(out).resolve();config=load_json(config_path)
    write_json(out/'preservation_before.json',file_guard(root))
    sources={};stats={}
    def record(path):
        path=Path(path);sources[path.relative_to(root).as_posix()]=fingerprint(path)
    record(config_path)
    for study,spec in config['studies'].items():
        directory=out/study;directory.mkdir()
        thesis=root/spec['thesis'];record(thesis)
        reader=PdfReader(thesis)
        # All pages are searched once; only the selected methodological evidence
        # is retained as text. The model need not receive the entire document.
        selected=page_selection(spec['reviewed_pdf_pages']);index=[];extracts=[]
        if not all(1<=n<=len(reader.pages) for n in selected):raise ValueError('Selected page outside PDF')
        for n,page in enumerate(reader.pages,1):
            text=page.extract_text() or ''
            counts={key:len(re.findall(pattern,text,re.I)) for key,pattern in config['keywords'].items()}
            if any(counts.values()):index.append({'pdf_page':n,**counts,'selected_for_review':n in selected})
            if n in selected:
                extracts.append({'pdf_page':n,'text_sha256':hashlib.sha256(text.encode()).hexdigest(),'text':text})
        write_csv(directory/'thesis_keyword_index.csv',index)
        write_json(directory/'selected_thesis_pages.json',{'source':spec['thesis'],'pages':extracts,
            'pagination_policy':'PDF pages are one-based. Main-body printed pages generally equal PDF minus 12; included journal articles and Roman-numbered appendices require their own printed numbering.'})
        integration=root/config['integration_run']/study
        record(integration/'summary.json');record(integration/'processed/questionnaires.csv')
        record(integration/'processed/fields.csv');record(integration/'reports/scoring_readiness.csv')
        record(integration/'source_manifest.json')
        definitions=[]
        for path in sorted((root/spec['directory']/'survey_data/raw/archive_2021_v1').rglob('*_design.pdf')):
            record(path);pdf=PdfReader(path);hits=[];pages=[]
            for n,page in enumerate(pdf.pages,1):
                text=page.extract_text() or ''
                matched=[key for key,pattern in config['keywords'].items() if re.search(pattern,text,re.I)]
                if matched:hits.append({'pdf_page':n,'categories':matched})
                if n<=2 or re.search(r'scor|penalt|time limit|minutes|minute|Sekunden|abgezogen|fraction|Punkte',text,re.I):
                    pages.append({'pdf_page':n,'text':text})
            definitions.append({'path':path.relative_to(root).as_posix(),'pages':len(pdf.pages),'keyword_pages':hits,'instruction_evidence':pages})
        write_json(directory/'questionnaire_definition_evidence.json',definitions)
        for rel in spec['additional_inputs']:record(root/rel)
        write_json(directory/'integration_evidence.json',load_json(integration/'summary.json'))
        stats[study]={'thesis_pages':len(reader.pages),'selected_thesis_pages':len(selected),'questionnaire_definitions':len(definitions)}
    write_json(out/'source_manifest.json',{'configuration':config,'inputs':sources,
        'packages':{'pypdf':importlib.metadata.version('pypdf')},'study_review_scope':stats})
    return stats


def finalize(root, out):
    root=Path(root).resolve();out=Path(out).resolve()
    manifest=load_json(out/'source_manifest.json')
    modified=[name for name,old in manifest['inputs'].items() if fingerprint(root/name)!=old]
    guard=verify_guard(root,load_json(out/'preservation_before.json'))
    required=['README.md','comparative_summary.md','external_sources.json']+[f'{name}/report.md' for name in manifest['configuration']['studies']]
    missing=[name for name in required if not (out/name).is_file()]
    link_failures=[]
    for path in out.rglob('*.md'):
        for target in re.findall(r'\]\(([^)]+)\)',path.read_text(encoding='utf-8')):
            if target.startswith(('http:','https:','#')):continue
            local=target.split('#')[0].strip('<>')
            if not (path.parent/local).exists():link_failures.append({'file':str(path.relative_to(out)),'target':target})
    checks={'passed':not modified and guard['passed'] and not missing and not link_failures,
            'modified_consumed_inputs':modified,'preservation':guard,
            'missing_reports':missing,'broken_local_links':link_failures,
            'participant_scores_calculated':False,'submissions_selected':False,'datasets_modified':False,
            'parity':'Same measure/rules/versions/availability/statistics/ambiguities/next-step checklist for all three studies; no scientific-priority ranking.'}
    write_json(out/'validation.json',checks)
    if not checks['passed']:raise ValueError('Scoring review documentation validation failed')
    return checks
