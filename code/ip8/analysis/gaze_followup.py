"""Integrate five bounded exploratory checks without changing sealed releases."""

import numpy as np
import pandas as pd

from ip8.analysis import gaze_followup_ismini as ismini
from ip8.analysis import gaze_followup_rebecca as rebecca
from ip8.analysis.gaze_followup_media import routes
from ip8.analysis.rebecca_rq3_phase3 import save_table, sealed
from ip8.io.tables import load_json, write_json
from ip8.provenance.store import sha256
from ip8.visualization.phase4 import setup


def range_summary(frame):
    source = frame.query('view == "fixed_perturbation_pairs" and status == "estimated"')
    return (source.groupby(['aoi_id','policy','contrast'])
            .agg(scenarios=('scenario','size'), min_effect=('effect','min'), max_effect=('effect','max'),
                 min_pairs=('pairs','min'), positive_intervals=('lower_95',lambda x:x.gt(0).sum()),
                 negative_intervals=('upper_95',lambda x:x.lt(0).sum())).reset_index())


def figure(out, name, frame, grouping, unit, title):
    plt,save=setup(out)
    fig,ax=plt.subplots(figsize=(10,max(3.2,.39*len(frame)+1.45)))
    frame=frame.dropna(subset=['effect']).reset_index(drop=True)
    n=len(frame)
    color=frame.policy.map({'Strict':'#32658a','Flexible':'#b15a37'})
    for i,row in frame.iterrows():
        ax.errorbar(row.effect,i,xerr=[[row.effect-row.lower_95],[row.upper_95-row.effect]],
                    color=color[i],fmt='o',capsize=3)
    ax.set(yticks=range(n),yticklabels=frame[grouping].astype(str).agg(' | '.join,axis=1),xlabel=unit,title=title)
    ax.axvline(0,lw=.8,color='.45');ax.invert_yaxis()
    save(fig,name)


def run(root, out, cfg):
    sources = {}
    def track(path):
        rel = path.relative_to(root).as_posix()
        if rel not in sources:
            sources[rel]=sha256(path)
        return sources[rel]

    def read(group,name,sub=None):
        directory=root/cfg[group]
        file,digest=sealed(directory,name if sub is None else sub+'/'+name)
        sources[file.relative_to(root).as_posix()]=digest
        return load_json(file) if file.suffix=='.json' else pd.read_parquet(file)

    stage=load_json(root/'configs/studies/gaze_metrics_stage_a.json')
    media=load_json(root/cfg['media_config'])
    track(root/'configs/studies/gaze_metrics_stage_a.json')
    track(root/cfg['media_config'])
    live=read('rebecca_recognition','sources.json')
    rec_cfg=read('rebecca_recognition','protocol.json')

    def trial_source(key,name):
        file=root/rec_cfg[key]/name
        if track(file)!=live[file.relative_to(root).as_posix()]:
            raise ValueError('Recognition trial source changed')
        return pd.read_parquet(file) if file.suffix=='.parquet' else pd.read_csv(file)

    tables={}
    tables['rebecca_recognition_effects'],tables['rebecca_recognition_diagnostics']=rebecca.run(read,trial_source)
    frames, geometry, _ = routes(root,out,cfg,media,track)
    tables.update(question_to_video=frames, sampled_polygon_geometry=geometry)
    pair_data=read('realistic_aoi','paired_measurements.parquet')
    all_aoi_effects=read('realistic_aoi','paired_effects.parquet')
    targets=['P1:'+name for name in cfg['targets']]
    tables['rendering_target_results']=all_aoi_effects[all_aoi_effects.aoi_id.isin(targets)]
    tables['rendering_probe_ranges']=range_summary(tables['rendering_target_results'])
    cohort=read('prepared','learning_episodes.parquet')
    aoi=read('prepared','aoi_dwell.parquet')
    ids = [f'{stimulus}:{aoi}' for stimulus,aoi in cfg['facade_comparison'].items()]
    comparison=aoi[aoi.aoi_id.isin(ids) & aoi.technical_base]
    prior=read('aoi_phase6','all_contrasts.parquet')
    tables['b6_prior_reference']=prior[prior.aoi_id.eq('P1M:B6') & prior.question.eq('RQ2_recall')]
    answers, reconciled=ismini.answers(*(read('survey',filename+'.parquet','ismini/processed') for filename in
                                          ('response_values','participant_links','fields')),
                                       frames,cohort.query('policy == "Strict" and condition == "M"'),
                                       cfg['turns']['direction_from_movie_only'])
    tables['turn_total_agreement']=reconciled.groupby('stimulus').agg(
        linked_episodes=('media_interval_id','size'),exact_totals=('video_scored_total','size')).reset_index()
    events,support,windows,approaches,facade=ismini.measure(root,cfg,stage,media,read,track,frames)
    windows=windows.merge(answers,on=['media_interval_id','item'],validate='many_to_one')
    if len(windows)!=161*7*2*4:
        raise ValueError('Incomplete intersection-feature inventory')
    tables.update(pupil_matches=events,pupil_match_support=support,pupil_effects=ismini.pupil_models(events),
                  turn_window_features=windows,turn_models=ismini.turn_models(windows,cohort),
                  pupil_approach_pairs=approaches,pupil_approach_effects=ismini.pupil_models(approaches),
                  facade_approach_ledgers=facade,
                  pupil_disjoint_window_effects=ismini.pupil_models(events[(events.event_s-events.control_s).abs().ge(1.3)]))
    tables['b6_exact_recall_effects'],tables['b6_exact_recall_support']=ismini.age_models(pair_data,comparison,facade)
    for name,frame in tables.items():
        save_table(out,name,frame)
    primary_rec=tables['rebecca_recognition_effects'].query(
        'spatial_feature == "Global RMS" and specification == "joint" and model == "joint" and effect_type in ["discrimination","criterion"]')
    figure(out,'rebecca_recognition_discrimination',primary_rec,['policy','feature','effect_type'],
           'Change on probit scale per feature increment','Rebecca | Discrimination and response criterion')
    figure(out,'pupil_entry_estimates',tables['pupil_effects'].query('adjusted'),['policy','stimulus','target'],
           'Matched pupil response (mm)','Ismini | Change after entering an AOI relative to within-video controls')
    figure(out,'pupil_approach_estimates',tables['pupil_approach_effects'].query('adjusted'),['policy','stimulus'],
           'Matched pupil response (mm)','Ismini | Pupil response near questionnaire-linked approaches')
    turns=tables['turn_models'].query('shift_s == 0 and support == .5')
    figure(out,'turn_window_model_estimates',turns,['policy','feature'],'Change in correct recall probability (pp)',
           'Ismini | Gaze around the questionnaire frame and turn recall')
    age=tables['b6_exact_recall_effects']
    figure(out,'b6_exact_recall_age_difference',age[age.omitted_score.isna()].assign(
        view=lambda x:x.source+' | support ≥ '+x.threshold.astype(str)),['policy','view'],
           'Older minus Younger dwell (pp)','Ismini P1:B6 and P2:B1 | Exact recall-score comparison')
    regions=tables['rendering_target_results'].query('view == "paired_primary" and contrast == "slope_change"')
    figure(out,'rendering_recall_slope_contrasts',regions,['policy','aoi_id'],'Realistic minus Mixed slope (recall points)',
           'Ismini | Change in recall association per +10 pp dwell')
    if any(sha256(root/path)!=digest for path,digest in sources.items()):
        raise ValueError('A follow-up source changed')
    write_json(out/'sources.json',sources)
    return {'questions_explored':5,'input_files':len(sources),'questionnaire_images_matched':len(frames),
            'matched_historical_turn_totals':len(reconciled),'turn_windows':len(windows),
            'matched_pupil_events':len(events)}
