"""Add the remaining temporal figures beside frozen outputs without overwriting them."""
from pathlib import Path
import re
import os
import pyarrow.parquet as pq
from ip8.io.tables import load_json,write_json
from ip8.provenance.store import sha256,fingerprint
from ip8.visualization.temporal_phase5 import complete_figure_parity


MAPPING={
    '01_model_coverage':'01_coverage','02_primary_estimates':'03_primary_coefficients',
    '03_model_sequence':'04_model_sequence','04_interactions':'05_interactions',
    '05_residual_diagnostics':'06_residual_diagnostics','06_residual_groups':'12_residual_groups',
    '07_participant_influence':'07_influence','08_ability_overlap':'13_ability_overlap',
    '09_subset_sensitivities':'14_subset_sensitivities'}
COMPARISON={'01_primary_comparison':'01_primary_comparison','02_common_set':'02_common_set',
            '03_cluster_robust_sensitivity':'04_cluster_OLS_comparison','04_interactions_comparison':'05_interactions_comparison'}


def run(root,out,source):
    root=Path(root).resolve();out=Path(out);source=Path(source).resolve()
    if not source.is_relative_to(root/'runs'):raise ValueError('Figure target must be an existing run under IP8/runs')
    ledger=load_json(source/'run.json')
    if ledger['status']!='complete' or ledger['command']!='rq1-temporal-phase5':raise ValueError('Expected a completed temporal-model run')
    if not all(sha256(source/n)==h for n,h in ledger['outputs'].items()):raise ValueError('Original temporal output seal failed')
    targets=[source/v/'figures'/(name+'.'+ext) for v in ['Strict','Flexible']
             for name in ['12_residual_groups','13_ability_overlap','14_subset_sensitivities'] for ext in ['png','svg','pdf']]
    targets += [source/'Comparison/figures'/('05_interactions_comparison.'+ext) for ext in ['png','svg','pdf']]
    readmes=[source/v/'README_figures_complete.md' for v in ['Strict','Flexible','Comparison']]+[source/'README_figures_complete.md']
    if any(p.exists() for p in targets+readmes+[source/'figure_parity_addendum.json']):raise ValueError('Append-only targets already exist; refuse overwrite')
    inputs={}
    for v in ['Strict','Flexible']:
        for name in ['coefficients','residual_by_age_style','episode_registry']:
            p=source/v/(name+'.parquet');inputs[p.relative_to(root).as_posix()]=fingerprint(p)
    review=root/'runs/2026-11-18_temporal_review_v1'
    for v in ['Strict','Flexible','Comparison']:
        p=review/v/'README.md';inputs[p.relative_to(root).as_posix()]=fingerprint(p)
    write_json(out/'source_manifest.json',inputs)
    write_json(out/'original_source_ledger.json',ledger)
    produced=complete_figure_parity(source)
    if set(produced)!=set(targets):raise ValueError('Unexpected output path set')
    for version in ['Strict','Flexible','Comparison']:
        old=review/version/'README.md';new=source/version/'README_figures_complete.md'
        text=old.read_text(encoding='utf-8')
        def relink(match):
            target=match.group(1)
            if re.match(r'^[a-z]+://',target):return match.group(0)
            return ']('+os.path.relpath((old.parent/target).resolve(),new.parent).replace('\\','/')+')'
        text=re.sub(r'\]\(([^)]+)\)',relink,text)
        text+='\n\n## Figure completion addendum, 2026-11-18\n\n'
        text+='The applicable baseline figure families are now complete. No input table, fitted model or estimate was changed. Earlier figures remain intact.\n\n'
        for p in produced:
            if p.parent.parent==new.parent and p.suffix=='.png':text+=f'- [{p.stem}](figures/{p.name})\n'
        text+='\nSee [the complete figure folder](figures/). All figures have PNG, SVG and PDF versions.\n'
        new.write_text(text,encoding='utf-8')
    manifest={'date':'2026-11-18','scope':'append-only figures and current README companions; no model refits',
        'baseline_family_mapping':MAPPING,'baseline_comparison_mapping':COMPARISON,
        'new_files':[p.relative_to(source).as_posix() for p in produced+readmes],
        'current_families_per_version':14,'current_comparison_families':5}
    for version in ['Strict','Flexible']:
        stems={p.stem for p in (source/version/'figures').glob('*.png')}
        if not set(MAPPING.values())<=stems or len(stems)!=14:raise ValueError('Version figure family parity failed')
    if set(p.name for p in (source/'Strict/figures').iterdir())!=set(p.name for p in (source/'Flexible/figures').iterdir()):raise ValueError('Strict/Flexible figure filenames differ')
    if not set(COMPARISON.values())<=set(p.stem for p in (source/'Comparison/figures').glob('*.png')):raise ValueError('Comparison baseline missing')
    write_json(source/'figure_parity_addendum.json',manifest)
    text='''# Temporal RMS Phase 5: complete reports and figure index

Updated 2026-11-18. This is the current documentation entry point after the
append-only figure completion. Original model outputs and historical README/run
seals remain unchanged. No models were refitted and no data were re-extracted.

- [Strict full report](Strict/README_figures_complete.md)
- [Flexible full report](Flexible/README_figures_complete.md)
- [Direct comparison](Comparison/README_figures_complete.md)
- [Scientific findings and limitations](../../docs/analysis/ismini_rq1_phase5_temporal.md)

## Figure folders

- [Strict figures](Strict/figures/): 14 families, each PNG/SVG/PDF.
- [Flexible figures](Flexible/figures/): the same 14 families and formats.
- [Comparison figures](Comparison/figures/): five families and formats.

Residuals grouped by age/rendering, participant ability-overlap plots, full/common/
no-Realistic sensitivity plots and direct interaction comparisons now match the
applicable baseline families from global RMS/entropy. Temporal-specific plots remain.

## Preservation and provenance

Original numerical release: [historical README](README.md), [original ledger](run.json).
The appended files are tracked by [figure parity addendum](figure_parity_addendum.json)
and the separate figure-completion run. Original ledger hashes still verify all
original files; they intentionally do not claim that the new figures existed then.
Use the current reports above for complete figure navigation.
'''
    (source/'README_figures_complete.md').write_text(text,encoding='utf-8')
    preserved=all(sha256(source/n)==h for n,h in ledger['outputs'].items())
    intact=all(fingerprint(root/n)==v for n,v in inputs.items())
    allnew=produced+readmes+[source/'figure_parity_addendum.json']
    write_json(out/'appended_files_manifest.json',{p.relative_to(root).as_posix():fingerprint(p) for p in allnew})
    checks={'passed':preserved and intact,'all_original_temporal_output_hashes_unchanged':preserved,
        'original_files_verified':len(ledger['outputs']),'consumed_inputs_unchanged':intact,
        'appended_figure_files':len(produced),'current_families_per_version':14,'current_comparison_families':5,
        'baseline_families_all_represented':True,'strict_flexible_filename_parity':True,'new_model_fits':False}
    write_json(out/'validation.json',checks)
    (out/'README.md').write_text('# Temporal figure-completion addendum\n\nAll omitted applicable baseline figure families were appended beside the original\nfigures. No source tables, coefficients, original figures or historical ledgers\nwere modified. Current reports: [general](../'+source.name+'/README_figures_complete.md),\n[Strict](../'+source.name+'/Strict/README_figures_complete.md),\n[Flexible](../'+source.name+'/Flexible/README_figures_complete.md),\n[Comparison](../'+source.name+'/Comparison/README_figures_complete.md).\n\nSee validation.json and appended_files_manifest.json for proof and output hashes.\n',encoding='utf-8')
    if not checks['passed']:raise ValueError('Append-only preservation failed')
    return checks
