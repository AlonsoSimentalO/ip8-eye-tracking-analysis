"""Complete temporal RMS: retain all strata, then apply declared analytical views."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import collections
import importlib.metadata
import numpy as np
import pyarrow.parquet as pq
from ip8.io.tables import load_json,write_json
from ip8.provenance.store import fingerprint,sha256
from ip8.surveys.sources import file_guard,verify_guard
from ip8.studies import Study
from ip8.analysis.preparation import write_table
from ip8.features.episodes import learning_arrays
from ip8.features.spatial import support_weights,spatial_values,fuse
from ip8.features.temporal import ledger,assemble,change
from ip8.analysis.phase5 import run_version


def eligibility(original,bins,floor):
    size=int(round(.3*len(bins)));chosen=bins[:size]+bins[-size:]
    reasons=[]
    if not original:reasons.append('phase4_whole_episode_policy_not_met')
    if any(r['rms'] is None for r in chosen):reasons.append('undefined_early_or_late_bin')
    if any(r['support_percent']<floor for r in chosen):reasons.append('early_or_late_bin_support_below_floor')
    return not reasons,'supported' if not reasons else ';'.join(reasons)


def run(root,out,config_path):
    root=Path(root);out=Path(out);cfg=load_json(config_path);study=Study(root,'ismini')
    before=file_guard(root);write_json(out/'preservation_before.json',before);inputs={};seals={}
    def track(p):inputs[p.relative_to(root).as_posix()]=fingerprint(p)
    track(Path(config_path));track(root/'requirements-stats.lock');track(root/'pyproject.toml')
    for key in ['phase4','phase5','gate_validation']:
        folder=root/cfg[key];track(folder/'run.json');seal=load_json(folder/'run.json')
        if seal['status']!='complete' or not all(sha256(folder/n)==h for n,h in seal['outputs'].items()):raise ValueError('Frozen source seal failed')
        seals[cfg[key]]=seal['outputs']
    original={}
    for version in cfg['versions']:
        p=root/cfg['phase4']/version/'episodes_all.parquet';track(p)
        original[version]={r['media_interval_id']:r for r in pq.read_table(p).to_pylist()}
        if len(original[version])!=483:raise ValueError('Full episode registry changed')
    p=root/cfg['phase5']/'score_scaling.json';track(p);scaling=load_json(p);write_json(out/'score_scaling.json',scaling)
    people_path=root/cfg['phase4']/'Strict/participants_all.parquet';track(people_path)
    write_table(out/'participants_all',pq.read_table(people_path).to_pylist())
    write_json(out/'protocol_before_extraction_and_modeling.json',cfg)
    write_json(out/'environment.json',{'packages':{d.metadata['Name']:d.version for d in importlib.metadata.distributions()}})
    cohort=list(original['Strict'].values());all_moments=[];raw_candidates=[];all_bins=[]
    analytical={v:[] for v in cfg['versions']};twenty={v:[] for v in cfg['versions']};raw_sensitivity={v:[] for v in cfg['versions']}
    comparisons=[];checks=[];count_samples=0;cases=[]
    for index,(episode,record,data) in enumerate(learning_arrays(study,cohort,track),1):
        t=data['recording_time_us'];count_samples+=len(t)
        weights,period=support_weights(t,episode['start_us'],episode['stop_us'],gap_limit=float('inf'))
        moment_rows=ledger(data,record.geometry,episode['start_us'],episode['stop_us'],weights,cfg['resolutions'])
        id=episode['media_interval_id'];all_moments.extend({'media_interval_id':id,**r} for r in moment_rows)
        raw10=assemble(moment_rows,10);raw20=assemble(moment_rows,20)
        raw_change10=change(raw10);raw_change20=change(raw20)
        # Native finite channels are retained irrespective of validity; no quality eligibility is generated here.
        base={**episode,'phase4_eligible_historical':episode['eligible'],'generation_exclusion_applied':False,
              'raw_temporal_rms_change_10':raw_change10,'raw_temporal_rms_change_20':raw_change20,
              'all_native_pairs_retained':True,'source_samples':len(t),'native_period_us':period,
              'source_time_gaps_over_5ms':int((np.diff(t)>5000).sum())}
        raw_candidates.append(base)
        total_raw_weight=sum(r['weight_us'] for r in moment_rows if r['bins']==1 and r['projection']=='both' and r['domain']=='all')
        source_rows=sum(r['source_overlap_rows'] for r in moment_rows if r['bins']==1 and r['projection']=='both' and r['domain']=='all')
        if source_rows!=len(t) or abs(total_raw_weight-weights.sum())>1e-4:raise ValueError('Raw ledger lost samples/time')
        for version,maxval in [('Strict',0),('Flexible',1)]:
            old=original[version][id];b10=assemble(moment_rows,10,maxval);b20=assemble(moment_rows,20,maxval);global_bin=assemble(moment_rows,1,maxval)[0]
            error=abs(global_bin['rms']-old['rms_spatial_dispersion'])
            xy,_,screen,_,_=fuse(data,record.geometry,maxval)
            direct=spatial_values(xy,screen,weights)['rms_spatial_dispersion']
            if error>1e-9 or abs(global_bin['rms']-direct)>1e-9:raise ValueError('Moment reconstruction differs from frozen RMS')
            if abs(100*global_bin['weight_us']/(episode['stop_us']-episode['start_us'])-old['overall_support_percent'])>1e-8:raise ValueError('Whole support changed')
            # Independently compute every bin from source coordinates, preserving interval clipping.
            maximum_bin_error=0.
            for n,bins in [(10,b10),(20,b20)]:
                edges=np.linspace(episode['start_us'],episode['stop_us'],n+1)
                for binrow,a,b in zip(bins,edges[:-1],edges[1:]):
                    clipped=np.maximum(0,np.minimum(t+weights,b)-np.maximum(t,a))
                    expected=spatial_values(xy,screen,clipped)['rms_spatial_dispersion']
                    value=binrow['rms']
                    if (expected is None)!=(value is None):raise ValueError('Undefined bin status differs')
                    if value is not None:maximum_bin_error=max(maximum_bin_error,abs(value-expected))
                    all_bins.append({'media_interval_id':id,'person_alias':old['person_alias'],'age_group':old['age_group'],
                        'condition':old['condition'],'phase':old['phase'],'route':old['route'],'version':version,'bins':n,**binrow})
            if maximum_bin_error>1e-9:raise ValueError('Bin moment/direct calculation mismatch')
            floor=cfg['temporal_bin_support_percent'][version]
            ok,reason=eligibility(old['eligible'],b10,floor);ok20,reason20=eligibility(old['eligible'],b20,floor)
            values={**old,'phase4_eligible':old['eligible'],'phase4_eligibility_reason':old['eligibility_reason'],
                'temporal_rms_change':change(b10),'temporal_rms_change_20':change(b20),
                'raw_temporal_rms_change':raw_change10,'early_rms_mean':float(np.mean([r['rms'] for r in b10[:3]])) if all(r['rms'] is not None for r in b10[:3]) else None,
                'late_rms_mean':float(np.mean([r['rms'] for r in b10[-3:]])) if all(r['rms'] is not None for r in b10[-3:]) else None,
                'eligible':bool(ok),'eligibility_reason':reason,'eligible_twenty_bins':bool(ok20),'twenty_bin_reason':reason20,
                'temporal_support_floor_percent':floor,'minimum_early_late_support_percent':min(r['support_percent'] for r in b10[:3]+b10[-3:]),
                'generation_rows_retained':True,'measurement_definition':'late_minus_early_mean_of_10_bin_local_RMS'}
            analytical[version].append(values)
            twenty[version].append({**values,'temporal_rms_change':change(b20),'eligible':bool(ok20),'eligibility_reason':reason20,
                                    'measurement_definition':'late_minus_early_mean_of_20_bin_local_RMS'})
            raw_sensitivity[version].append({**values,'temporal_rms_change':raw_change10,'measurement_definition':'unfiltered_raw_10_bin_temporal_change'})
            comparisons.append({'media_interval_id':id,'person_alias':old['person_alias'],'age_group':old['age_group'],
                'condition':old['condition'],'version':version,'eligible_10':ok,'eligible_20':ok20,
                'change_10':change(b10),'change_20':change(b20),'raw_change_10':raw_change10})
            checks.append({'media_interval_id':id,'version':version,'frozen_global_rms_error':error,
                           'maximum_bin_direct_error':maximum_bin_error,'all_source_samples_retained':source_rows==len(t)})
        if index%90==0:print(f'Temporal ledger and both analytical views: {index}/483',flush=True)
    write_table(out/'generation/raw_episode_candidates_all',raw_candidates)
    write_table(out/'generation/moments_all_validity_strata',all_moments)
    write_table(out/'bin_views_all',all_bins);write_table(out/'definition_sensitivity',comparisons);write_table(out/'numerical_regressions',checks)
    ids={v:{r['media_interval_id'] for r in rows if r['eligible']} for v,rows in analytical.items()}
    if not ids['Strict']<=ids['Flexible']:raise ValueError('Primary temporal cohort nesting changed')
    if len(ids['Strict'])!=161 or len(ids['Flexible'])!=272:raise ValueError('Counts differ from pre-extraction support audit')
    cfg={**cfg,'common_set_episodes':len(ids['Strict'])}
    write_json(out/'applied_protocol.json',cfg)
    results={}
    for version in cfg['versions']:
        extra={'S_window20_M3':[r for r in twenty[version] if r['eligible']],
               'S_raw_M3':[r for r in raw_sensitivity[version] if r['eligible']]}
        results[version]=run_version(out/version,version,analytical[version],scaling,ids['Strict'],cfg,extra_model_data=extra)
    from ip8.analysis.phase5_report import comparison
    compared=comparison(out/'Comparison',results,cfg)
    from ip8.visualization.temporal_phase5 import figures,compare_figures,complete_figure_parity
    for version in cfg['versions']:figures(out/version,version,results[version],all_bins,cfg)
    compare_figures(out/'Comparison',results,compared,cfg)
    complete_figure_parity(out)
    from ip8.analysis.temporal_report import reports
    summary=reports(out,cfg,results,compared,raw_candidates,all_bins,comparisons,checks,count_samples,len(all_moments))
    files={v:{p.relative_to(out/v).as_posix() for p in (out/v).rglob('*') if p.is_file()} for v in cfg['versions']}
    if files['Strict']!=files['Flexible']:raise ValueError('Matched analysis/report deliverable parity failed')
    write_json(out/'deliverable_parity.json',{'passed':True,'files':sorted(files['Strict'])})
    preserved=verify_guard(root,before);intact=all(fingerprint(root/n)==v for n,v in inputs.items())
    prior_ok={name:all(sha256(root/name/n)==h for n,h in seal.items()) for name,seal in seals.items()}
    validation={'passed':preserved['passed'] and intact and all(prior_ok.values()),'historical_preservation':preserved,
        'consumed_inputs_unchanged':intact,'frozen_releases_unchanged':prior_ok,
        'generation_all_483_episodes_retained':len(raw_candidates)==483,'generation_source_samples':count_samples,
        'source_samples_not_quality_excluded':all(r['all_source_samples_retained'] for r in checks),
        'maximum_global_RMS_regression_error':max(r['frozen_global_rms_error'] for r in checks),
        'maximum_bin_direct_crosscheck_error':max(r['maximum_bin_direct_error'] for r in checks),
        'exact_same_strict_flexible_deliverables':True,'other_RQs_or_new_metric_families_started':False}
    write_json(out/'source_manifest.json',inputs);write_json(out/'validation.json',validation)
    with ZipFile(out/'execution_code_snapshot.zip','w',compression=ZIP_DEFLATED) as archive:
        for p in sorted((root/'code/ip8').rglob('*.py')):archive.write(p,p.relative_to(root).as_posix())
        archive.write(Path(config_path),Path(config_path).relative_to(root).as_posix())
    if not validation['passed']:raise ValueError('Temporal extraction/modeling preservation failed')
    return {'summary':summary,'validation_passed':True,'other_RQs_started':False}
