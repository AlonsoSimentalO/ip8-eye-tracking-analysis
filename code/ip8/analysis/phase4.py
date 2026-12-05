"""Parallel Strict/Flexible descriptive Phase 4, with explicit factorial comparison."""
from pathlib import Path
import collections
import numpy as np
import pyarrow.parquet as pq
from ip8.studies import Study
from ip8.io.tables import read_csv,load_json,write_json,write_csv
from ip8.provenance.store import fingerprint,sha256
from ip8.surveys.sources import file_guard,verify_guard
from ip8.analysis.preparation import supplied_table,write_table,descriptive
from ip8.features.episodes import learning_arrays
from ip8.features.spatial import fuse,support_weights,spatial_values,temporal_support

DEMOGRAPHICS=['Expertise','Gender','LanguagesSpoken','SleepHours','NewLanguageLearning','MemoryTraining','EducationalLevel']


def eligible(overall,minimum,policy):
    return bool(overall>=policy['overall_percent'] and minimum>=policy['bin_minimum_percent'])


def rank_correlation(x,y):
    """Descriptive tied-rank correlation only; no p-values or independent-trial claim."""
    if len(x)<3 or len(set(x))<2 or len(set(y))<2:return None
    def ranks(a):
        _,inverse,counts=np.unique(a,return_inverse=True,return_counts=True)
        return (np.cumsum(counts)-(counts-1)/2)[inverse]
    return float(np.corrcoef(ranks(x),ranks(y))[0,1])


def run(root,out,config_path):
    root=Path(root);out=Path(out);cfg=load_json(config_path);study=Study(root,'ismini');guard=file_guard(root);inputs={}
    write_json(out/'preservation_before.json',guard)
    def track(p):inputs[p.relative_to(root).as_posix()]=fingerprint(p)
    track(Path(config_path));track(study.manifest_path);track(study.config_path);track(root/cfg['score_review'])
    preparation=root/cfg['preparation'];phase3=root/cfg['phase3']
    for directory in [preparation,phase3]:
        track(directory/'run.json');seal=load_json(directory/'run.json')
        if seal['status']!='complete' or not all(sha256(directory/n)==h for n,h in seal['outputs'].items()):raise ValueError('Prior release seal failed')
    people_source=preparation/'phase1/participants_scores.parquet';grid_source=preparation/'phase2/participant_episode_support.parquet'
    track(people_source);track(grid_source)
    people=pq.read_table(people_source).to_pylist();grid=pq.read_table(grid_source).to_pylist();episodes=[r for r in grid if r['captured']]
    if len(episodes)!=483 or len(people)!=81:raise ValueError('Expected 483 episodes from 81 participants')
    demographics={}
    for name in cfg['demographic_sources']:
        path=root/name;track(path);rows,extra=supplied_table(path)
        for r in rows:
            code=r['candidate_code']
            if code in demographics:raise ValueError('Duplicate demographic participant')
            demographics[code]={**{f:r[f] for f in DEMOGRAPHICS},'demographic_source':name,
                                'demographic_source_sha256':sha256(path),'demographic_source_row':r['source_csv_record_ordinal']}
    if set(demographics)!={r['candidate_code'] for r in people}:raise ValueError('Demographic/score code mismatch')
    people=[{**p,**demographics[p['candidate_code']]} for p in people];bycode={p['candidate_code']:p for p in people}
    prior_values={(r['media_interval_id'],r['variant']):r for r in read_csv(phase3/'candidate_values.csv')}
    track(phase3/'candidate_values.csv');prior_support={r['media_interval_id']:r for r in read_csv(phase3/'episode_support.csv')};track(phase3/'episode_support.csv')
    allrows={v:[] for v in cfg['versions']};timebins={v:[] for v in cfg['versions']};pair_counts=collections.Counter();regression_diffs=[]
    for index,(episode,record,data) in enumerate(learning_arrays(study,episodes,track),1):
        t=data['recording_time_us'];start=episode['start_us'];stop=episode['stop_us'];weights,period=support_weights(t,start,stop,cfg['gap_limit_us']);duration=stop-start
        pair_counts.update(zip(data['validity_left'].tolist(),data['validity_right'].tolist()))
        if np.any((data['validity_left']==1)&(data['validity_right']!=3)) or np.any((data['validity_right']==1)&(data['validity_left']!=3)):
            raise ValueError('Unseen code-1 pairing; interpretation requires review')
        strict_screen=None
        for version,policy in cfg['versions'].items():
            xy,valid,screen,eye_mask,anyscreen=fuse(data,record.geometry,policy['max_validity'])
            feature=spatial_values(xy,screen,weights,cfg['grid']);bins,longest=temporal_support(t,weights,screen,start,stop,cfg['time_bins'])
            overall=100*weights[screen].sum()/duration;minimum=100*min(bins);ok=eligible(overall,minimum,policy)
            code1=(data['validity_left']==1)|(data['validity_right']==1)
            if version=='Strict':strict_screen=screen
            reasons=[]
            if overall<policy['overall_percent']:reasons.append('overall_support_below_threshold')
            if minimum<policy['bin_minimum_percent']:reasons.append('temporal_bin_support_below_threshold')
            old=prior_values[(episode['media_interval_id'],'strict_time' if version=='Strict' else 'code01_time')]
            for field in cfg['features']:
                error=abs(feature[field]-float(old[field])) if feature[field] is not None and old[field] else None
                if error is None or error>1e-10:raise ValueError('Phase 3 feature regression failed')
                regression_diffs.append(error)
            if version=='Strict' and abs(overall-float(prior_support[episode['media_interval_id']]['fused_on_display_time_percent']))>1e-9:raise ValueError('Strict support regression failed')
            row={**episode,**bycode[episode['candidate_code']],**feature,'version':version,'analytical_role':policy['role'],
                 'overall_support_percent':float(overall),'minimum_bin_support_percent':minimum,'longest_unsupported_seconds':longest,
                 'eligible':ok,'eligibility_reason':'supported' if ok else ';'.join(reasons),'source_rows':len(t),
                 'on_display_support_seconds':float(weights[screen].sum()/1e6),'fused_on_display_rows':int(screen.sum()),
                 'both_eyes_contributing_rows':int((eye_mask==3).sum()),'one_eye_contributing_rows':int(np.isin(eye_mask,[1,2]).sum()),
                 'off_display_rows':int((valid&~screen).sum()),'no_eligible_eye_rows':int((~valid).sum()),
                 'code1_pair_rows':int(code1.sum()),'code1_supported_time_percent_of_episode':float(100*weights[screen&code1].sum()/duration) if version=='Flexible' else 0.,
                 'code1_fraction_of_supported_time_percent':float(100*weights[screen&code1].sum()/weights[screen].sum()) if version=='Flexible' and screen.any() else 0.,
                 'new_on_display_support_seconds_vs_code0':float(weights[screen&~strict_screen].sum()/1e6) if version=='Flexible' else 0.,
                 'native_period_us':period,'feature_eligibility_applied':True,'feature_eligibility_decided':True,
                 'preparation_support_status':episode['support_status'],
                 'support_status':'eligible_under_declared_version_policy' if ok else 'retained_but_unsupported_under_declared_version_policy'}
            allrows[version].append(row)
            for i,b in enumerate(bins):timebins[version].append({'media_interval_id':episode['media_interval_id'],'candidate_code':episode['candidate_code'],
                                                            'temporal_bin':i+1,'support_percent':100*b,'eligible':ok})
        if index%90==0:print(f'Extracted both versions: {index}/483 episodes',flush=True)
    write_json(out/'protocol.json',cfg);write_json(out/'validity_evidence.json',{**cfg['validity_evidence'],
        'access_date':cfg['date'],'observed_pairs':{f'{a},{b}':n for (a,b),n in sorted(pair_counts.items())},
        'pairing_checks_passed':True,'code2_3_4_never_accepted':True})
    version_data={}
    for name,rows in allrows.items():version_data[name]=analyze_version(out/name,name,rows,people,timebins[name],cfg)
    from .phase4_comparison import compare
    comparison=compare(out/'Comparison',allrows,people,cfg)
    from ip8.visualization.phase4 import version_figures,comparison_figures
    for name,rows in allrows.items():version_figures(out/name,name,rows,version_data[name],cfg)
    comparison_figures(out/'Comparison',allrows,comparison,cfg)
    from .phase4_report import reports
    reports(out,allrows,version_data,comparison,cfg)
    files={v:{str(p.relative_to(out/v)) for p in (out/v).rglob('*') if p.is_file()} for v in cfg['versions']}
    if files['Strict']!=files['Flexible']:raise ValueError('Strict/Flexible deliverable parity failed')
    write_json(out/'deliverable_parity.json',{'passed':True,'same_table_report_figure_names':True,'files':sorted(files['Strict'])})
    original_ok=all(fingerprint(root/n)==old for n,old in inputs.items());preservation=verify_guard(root,guard)
    checks={'passed':original_ok and preservation['passed'],'consumed_sources_unchanged':original_ok,'historical_preservation':preservation,
            'feature_regressions':len(regression_diffs),'maximum_phase3_difference':max(regression_diffs),
            'strict_eligible_matches_approved_count':sum(r['eligible'] for r in allrows['Strict'])==226,
            'all_483_rows_retained_per_version':all(len(r)==483 for r in allrows.values()),'all_81_people_retained_per_version':True,
            'deliverable_parity_passed':True,'no_inferential_tests_or_models':True,'phase5_executed':False}
    if not checks['strict_eligible_matches_approved_count']:raise ValueError('Strict eligibility count differs from the reference release')
    write_json(out/'source_manifest.json',inputs);write_json(out/'validation.json',checks)
    result={'versions':{v:version_data[v]['summary'] for v in cfg['versions']},'comparison':comparison['summary'],'phase5_executed':False,'validation_passed':checks['passed']}
    write_json(out/'summary.json',result)
    if not checks['passed']:raise ValueError('Preservation checks failed')
    return result


def analyze_version(folder,name,rows,people,bins,cfg):
    folder.mkdir(parents=True);selected=[r for r in rows if r['eligible']];chosen={r['candidate_code'] for r in selected}
    write_table(folder/'episodes_all',rows);write_table(folder/'temporal_bins_all',bins)
    participant_rows=[];person_styles=[]
    for p in people:
        local=[r for r in selected if r['candidate_code']==p['candidate_code']]
        participant_rows.append({**p,'version':name,'eligible_episodes':len(local),'has_eligible_episode':bool(local),'eligible_styles':','.join(sorted({r['condition'] for r in local}))})
        for style in ['A','M','R']:
            part=[r for r in local if r['condition']==style]
            person_styles.append({**p,'version':name,'condition':style,'eligible_routes':len(part),
                                  **{f:float(np.mean([r[f] for r in part])) if part else None for f in cfg['features']}})
    write_table(folder/'participants_all',participant_rows);write_table(folder/'person_style_features',person_styles)
    coverage=[];features=[];variables=[];categories=[];relationships=[]
    for age in ['Younger','Older']:
        for style in ['A','M','R']:
            allgroup=[r for r in rows if r['age_group']==age and r['condition']==style];group=[r for r in allgroup if r['eligible']]
            ps=[r for r in person_styles if r['age_group']==age and r['condition']==style and r['eligible_routes']>0]
            coverage.append({'age_group':age,'condition':style,'available_episodes':len(allgroup),'eligible_episodes':len(group),'eligible_participants':len(ps),
                             'eligible_two_routes':sum(r['eligible_routes']==2 for r in ps),'eligible_percent':100*len(group)/len(allgroup)})
            for field in cfg['features']:
                if group:features.append({'age_group':age,'condition':style,'feature':field,'unit':'eligible episode','participants':len(ps),**descriptive([r[field] for r in group])})
            for field in ['MRT40','VSM24','Expertise','LanguagesSpoken']:
                vals=[float(r[field]) for r in ps if r[field] not in [None,'']]
                variables.append({'age_group':age,'condition':style,'variable':field,'unit':'unique participant within style','available':len(vals),'missing':len(ps)-len(vals),
                                  **(descriptive(vals) if vals else {'n':0})})
            for field in ['Gender','SleepHours','NewLanguageLearning','MemoryTraining','EducationalLevel']:
                counts=collections.Counter(r[field] for r in ps)
                for level,count in sorted(counts.items()):categories.append({'age_group':age,'condition':style,'variable':field,'source_level':level,'participants':count})
            for feature in cfg['features']:
                for score in ['MRT40','VSM24']:
                    relationships.append({'age_group':age,'condition':style,'feature':feature,'score':score,'participants':len(ps),
                                          'descriptive_spearman':rank_correlation([r[score] for r in ps],[r[feature] for r in ps]),
                                          'unit':'one unweighted route-mean per person/style; no p-value or adjustment'})
    for filename,table in [('coverage_by_age_style',coverage),('feature_descriptives',features),('participant_variable_descriptives',variables),
                           ('demographic_composition',categories),('exploratory_relationships',relationships)]:write_table(folder/filename,table)
    availability=[]
    for scope,ps in [('all_registered',people),('eligible_any_episode',[p for p in people if p['candidate_code'] in chosen])]:
        for field in ['MRT40','VSM24','exact_age_years']+DEMOGRAPHICS:
            availability.append({'scope':scope,'variable':field,'people':len(ps),'available':sum(p[field] not in [None,''] for p in ps),
                                 'missing':sum(p[field] in [None,''] for p in ps)})
    write_table(folder/'variable_availability',availability)
    summary={'version':name,'role':cfg['versions'][name]['role'],'registered_episodes':len(rows),'registered_people':len(people),
             'eligible_episodes':len(selected),'eligible_people':len(chosen),'people_with_no_eligible_episode':len(people)-len(chosen),
             'coverage_by_age_style':coverage,'mean_code1_share_of_supported_time_eligible':float(np.mean([r['code1_fraction_of_supported_time_percent'] for r in selected])) if selected else None}
    write_json(folder/'summary.json',summary)
    return {'summary':summary,'person_styles':person_styles,'relationships':relationships,'participants':participant_rows,'bins':bins}
