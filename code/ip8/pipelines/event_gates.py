"""Reproducible Gate 1/2 entry point; later gates are deliberately absent."""
from pathlib import Path
import shutil
from zipfile import ZipFile,ZIP_DEFLATED
from ip8.io.tables import load_json,write_json
from ip8.provenance.store import fingerprint,sha256,code_digest
from ip8.surveys.sources import file_guard,verify_guard
from ip8.studies import Study
from ip8.validation.event_reference import extract
from ip8.analysis.event_gates import run


def complete(root,out,cfgpath):
    """Finish an in-progress technical run after its reference and population checks."""
    from ip8.validation.event_supplement import supplemental_checks
    from ip8.validation.event_transfer import transfer_examples
    from ip8.visualization.event_gates import figures
    from ip8.analysis.event_gate_report import generate
    root=Path(root);out=Path(out);cfg=load_json(cfgpath)
    supplemental_checks(out,cfg)
    inputs=load_json(out/'source_manifest.json')
    def track(p):inputs[p.relative_to(root).as_posix()]=fingerprint(p)
    transfer_examples(Study(root,'ismini'),out,cfg,track)
    write_json(out/'source_manifest.json',inputs)
    figures(out)
    return seal(root,out,cfgpath)


def seal(root,out,cfgpath):
    """Seal completed technical tables; permits resuming reporting without detector reruns."""
    from ip8.analysis.event_gate_report import generate
    root=Path(root);out=Path(out);cfg=load_json(cfgpath)
    inputs=load_json(out/'source_manifest.json')
    summary=generate(out,cfg)
    import numpy as np
    import pyarrow.parquet as pq
    from ip8.features.events import projection
    from ip8.features.spatial import fuse
    # Independent support check: event-geometry qualification did not alter spatial pilot masks.
    count=0
    manifest=load_json(out/'references/reference_manifest.json')
    for meta in manifest['segments']:
        with np.load(out/'references'/meta['file']) as z:data={k:z[k] for k in z.files}
        for maxval in [0,1]:
            event_mask=projection(data,meta['geometry'],maxval)[2]
            spatial_mask=fuse(data,meta['geometry'],maxval)[2]
            if not np.array_equal(event_mask,spatial_mask):raise ValueError('Temporal pilot mask differs from frozen spatial policy')
            count+=1
    geo=pq.read_table(out/'geometry_validation.parquet').to_pylist()
    if any(r['numeric_export_rows']!=r['exact_rounded_2dp'] for r in geo):raise ValueError('Candidate geometry did not generalize numerically')
    media=load_json(out/'reference_media_geometry_audit.json')
    if any(len(v)!=1 for v in media['workbooks'].values()):raise ValueError('Reference media geometry changes within workbook; amplitude audit requires adaptation')
    preservation=verify_guard(root,load_json(out/'preservation_before.json'))
    intact=all(fingerprint(root/n)==v for n,v in inputs.items())
    sealed={}
    for label in ['phase4','phase5']:
        prior=root/cfg[label];ledger=load_json(prior/'run.json')
        sealed[label]=all(sha256(prior/n)==h for n,h in ledger['outputs'].items())
    # Preserve the exact operational code/config snapshot without creating another maintained implementation.
    with ZipFile(out/'execution_code_snapshot.zip','w',compression=ZIP_DEFLATED) as z:
        for p in sorted((root/'code/ip8').rglob('*.py')):z.write(p,p.relative_to(root).as_posix())
        for p in [Path(cfgpath),root/'requirements-events.lock',root/'requirements-stats.lock',root/'requirements-viz.lock',root/'requirements-core.lock',root/'pyproject.toml']:
            z.write(p,p.relative_to(root).as_posix())
    checks={'passed':preservation['passed'] and intact and all(sealed.values()),
        'consumed_sources_unchanged':intact,'historical_preservation':preservation,
        'frozen_release_output_hashes_unchanged':sealed,'temporal_masks_equal_original_policy':count,
        'all_483_episodes_audited_in_both_policies':len(pq.read_table(out/'population_support_audit.parquet'))==966,
        'reference_geometry_exact_comparisons':summary['geometry_exact_at_export_precision'],
        'media_geometry_constant_per_workbook':True,'execution_package_sha256':code_digest(),
        'entry_run_package_hash_note':'Initial run hash dates reference-extraction bootstrap; environment.json records detector execution hash; final code/config archive preserves all Gate1/2 components.',
        'no_new_association_models':True,'no_full_cohort_event_feature_release':True,'gates3_4_executed':False}
    write_json(out/'validation.json',checks)
    if not checks['passed'] or not checks['all_483_episodes_audited_in_both_policies']:raise ValueError('Final integrity check failed')
    return {'summary':summary,'technical_validation_passed':True,
            'historical_event_equivalence_certified':False,'gates3_4_executed':False}


def execute(root,out,cfgpath):
    root=Path(root);out=Path(out);write_json(out/'preservation_before.json',file_guard(root))
    inputs={}
    def track(p):inputs[p.relative_to(root).as_posix()]=fingerprint(p)
    extract(Study(root,'ismini'),out/'references',track)
    write_json(out/'source_manifest.json',inputs)
    result=run(root,out,cfgpath);write_json(out/'technical_execution_summary.json',result)
    return complete(root,out,cfgpath)
