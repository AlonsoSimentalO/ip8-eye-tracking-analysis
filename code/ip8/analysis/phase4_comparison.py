"""Separate processing differences from support-policy composition changes."""
import collections
import numpy as np
from ip8.analysis.preparation import write_table,descriptive
from ip8.io.tables import write_json,read_csv
from .phase4 import eligible


def compare(folder,versions,people,cfg):
    folder.mkdir(parents=True);strict={r['media_interval_id']:r for r in versions['Strict']};flex={r['media_interval_id']:r for r in versions['Flexible']}
    if set(strict)!=set(flex) or len(strict)!=483:raise ValueError('Version episode universes differ')
    transitions=[];factorial=[];paired=[];decomposition=[]
    for key,s in strict.items():
        f=flex[key];state=('both' if s['eligible'] and f['eligible'] else 'strict_only' if s['eligible'] else 'flexible_only' if f['eligible'] else 'neither')
        transitions.append({k:s[k] for k in ['media_interval_id','candidate_code','age_group','condition','route']}|
                           {'Strict_eligible':s['eligible'],'Flexible_eligible':f['eligible'],'membership':state,
                            'Strict_support_percent':s['overall_support_percent'],'Flexible_support_percent':f['overall_support_percent'],
                            'Strict_minimum_bin_percent':s['minimum_bin_support_percent'],'Flexible_minimum_bin_percent':f['minimum_bin_support_percent']})
        for field in cfg['features']:
            paired.append({'media_interval_id':key,'candidate_code':s['candidate_code'],'age_group':s['age_group'],'condition':s['condition'],
                           'feature':field,'strict_value':s[field],'code01_value':f[field],'signed_processing_difference':f[field]-s[field],
                           'absolute_processing_difference':abs(f[field]-s[field]),'common_eligible':s['eligible'] and f['eligible'],
                           'unit':'same episode, same feature, processing only'})
    for age in ['Younger','Older']:
        for style in ['A','M','R']:
            for processing,rows in versions.items():
                for threshold,policy in cfg['versions'].items():
                    subset=[r for r in rows if r['age_group']==age and r['condition']==style and eligible(r['overall_support_percent'],r['minimum_bin_support_percent'],policy)]
                    factorial.append({'age_group':age,'condition':style,'validity_processing':processing,'threshold_policy':threshold,
                                      'eligible_episodes':len(subset),'eligible_people':len({r['candidate_code'] for r in subset})})
            a=[r for r in versions['Strict'] if r['age_group']==age and r['condition']==style and r['eligible']]
            b=[r for r in versions['Flexible'] if r['age_group']==age and r['condition']==style and r['eligible']]
            for field in cfg['features']:
                sa=float(np.mean([r[field] for r in a])) if a else None
                fa=float(np.mean([flex[r['media_interval_id']][field] for r in a])) if a else None
                fb=float(np.mean([r[field] for r in b])) if b else None
                decomposition.append({'age_group':age,'condition':style,'feature':field,'strict_mean_on_strict_set':sa,
                                      'code01_mean_on_strict_set':fa,'code01_mean_on_flexible_set':fb,
                                      'processing_first_delta':fa-sa if fa is not None and sa is not None else None,
                                      'composition_after_processing_delta':fb-fa if fb is not None and fa is not None else None,
                                      'total_version_mean_difference':fb-sa if fb is not None and sa is not None else None,
                                      'interpretation':'Arithmetic path: change mask on fixed Strict set, then change eligibility at fixed code01 processing; not causal attribution.'})
    membership=[]
    for p in people:
        a=[r for r in versions['Strict'] if r['candidate_code']==p['candidate_code'] and r['eligible']]
        b=[r for r in versions['Flexible'] if r['candidate_code']==p['candidate_code'] and r['eligible']]
        membership.append({**p,'Strict_eligible_episodes':len(a),'Flexible_eligible_episodes':len(b),
                           'participant_membership':'both' if a and b else 'strict_only' if a else 'flexible_only' if b else 'neither'})
    composition=[]
    for age in ['Younger','Older']:
        for state in ['both','strict_only','flexible_only','neither']:
            ps=[p for p in membership if p['age_group']==age and p['participant_membership']==state]
            for field in ['MRT40','VSM24','Expertise','LanguagesSpoken']:
                composition.append({'age_group':age,'participant_membership':state,'field':field,
                                    **(descriptive([float(p[field]) for p in ps]) if ps else {'n':0})})
    paired_summary=[]
    for field in cfg['features']:
        for scope in ['all_483','common_eligible']:
            ps=[r for r in paired if r['feature']==field and (scope=='all_483' or r['common_eligible'])]
            paired_summary.append({'feature':field,'scope':scope,**descriptive([r['absolute_processing_difference'] for r in ps])})
    for name,rows in [('episode_membership',transitions),('factorial_coverage',factorial),('paired_processing_differences',paired),
                      ('version_mean_decomposition',decomposition),('participants_membership',membership),
                      ('participant_composition_descriptives',composition),('paired_difference_summary',paired_summary)]:write_table(folder/name,rows)
    for filename,keys,fields in [('exploratory_relationships',['age_group','condition','feature','score'],['participants','descriptive_spearman']),
                                  ('feature_descriptives',['age_group','condition','feature'],['n','participants','mean','median','q25','q75']),
                                  ('demographic_composition',['age_group','condition','variable','source_level'],['participants']),
                                  ('participant_variable_descriptives',['age_group','condition','variable'],['n','mean','median','q25','q75'])]:
        a={tuple(r[k] for k in keys):r for r in read_csv(folder.parent/'Strict'/f'{filename}.csv')}
        b={tuple(r[k] for k in keys):r for r in read_csv(folder.parent/'Flexible'/f'{filename}.csv')}
        joined=[]
        for key in sorted(set(a)|set(b)):
            row=dict(zip(keys,key))
            for field in fields:
                for name,table in [('Strict',a),('Flexible',b)]:
                    value=table.get(key,{}).get(field);row[name+'_'+field]=float(value) if value not in [None,''] else None
                x=row['Strict_'+field];y=row['Flexible_'+field];row['difference_'+field]=y-x if x is not None and y is not None else None
            joined.append(row)
        write_table(folder/(filename+'_comparison'),joined)
    summary={'episode_membership':dict(collections.Counter(r['membership'] for r in transitions)),
             'participant_membership':dict(collections.Counter(r['participant_membership'] for r in membership)),
             'factorial_coverage':factorial,'paired_difference_summary':paired_summary,
             'mask_vs_threshold_effects_separated':True,'no_causal_decomposition_claim':True}
    write_json(folder/'summary.json',summary)
    return {'summary':summary,'transitions':transitions,'paired':paired,'decomposition':decomposition,'factorial':factorial,'membership':membership}
