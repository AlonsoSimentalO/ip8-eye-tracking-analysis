from pathlib import Path
import argparse
import json
import sys
from ip8.studies import Study
from ip8.io.tables import load_json,write_json,write_csv
from ip8.provenance.store import new_run,finish_run,verify_baseline,code_digest


def root_path(explicit=None):
    if explicit:return Path(explicit).resolve()
    for path in [Path.cwd(),*Path.cwd().parents,*Path(__file__).resolve().parents]:
        if (path/'configs/studies').is_dir() and (path/'Ismini').is_dir():return path
    raise ValueError('Specify --root with the IP8 workspace')


def main(argv=None):
    parser=argparse.ArgumentParser(description='Shared IP8 data workflows; legacy files are read-only')
    parser.add_argument('--root');sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('gaze-metrics-stage-a',help='Validate new pupil and event metrics without association models')
    p.add_argument('--config',default='configs/studies/gaze_metrics_stage_a.json');p.add_argument('--output')
    p.add_argument('--component',required=True,choices=['pupil','ismini-events','rebecca-events','ismini-dynamic-events'])
    p=sub.add_parser('gaze-metrics-stage-b',help='Analyze admitted pupil and eye-movement measures within studies')
    p.add_argument('--config',default='configs/studies/gaze_metrics_stage_b.json');p.add_argument('--output')
    p=sub.add_parser('gaze-followup',help='Investigate stimulus-locked and recognition follow-up questions')
    p.add_argument('--config',default='configs/studies/gaze_followup.json');p.add_argument('--output')
    p=sub.add_parser('ismini-aoi-realistic',help='Compare homologous Mixed and Realistic AOIs and immediate turn recall')
    p.add_argument('--config',default='configs/studies/ismini_aoi_realistic.json');p.add_argument('--output')
    p=sub.add_parser('rebecca-rq3-recognition',help='Estimate gaze and age associations with Rebecca scene recognition')
    p.add_argument('--config',default='configs/studies/rebecca_rq3_recognition.json');p.add_argument('--output')
    p=sub.add_parser('rebecca-rq3-age',help='Expand Rebecca RQ3 with continuous age and matched JRD comparisons')
    p.add_argument('--config',default='configs/studies/rebecca_rq3_age.json');p.add_argument('--output')
    p=sub.add_parser('rebecca-rq3-phase4',help='Benchmark gaze and JRD prediction on held-out Rebecca participants')
    p.add_argument('--config',default='configs/studies/rebecca_rq3_phase4.json');p.add_argument('--output')
    p=sub.add_parser('rebecca-rq3-phase35',help='Validate additional Rebecca gaze features or fit the gated extension')
    p.add_argument('--config',default='configs/studies/rebecca_rq3_phase35.json')
    p.add_argument('--validated');p.add_argument('--output')
    p=sub.add_parser('rebecca-rq3-phase3',help='Estimate Rebecca spatial gaze and subsequent JRD associations')
    p.add_argument('--config',default='configs/studies/rebecca_rq3_phase3.json');p.add_argument('--output')
    p=sub.add_parser('rebecca-rq3-quality-audit',help='Compare frozen Rebecca policies without reading outcomes')
    p.add_argument('--config',default='configs/studies/rebecca_rq3_phase3.json');p.add_argument('--output')
    p=sub.add_parser('rebecca-rq3-prepare',help='Verify Rebecca learning and JRD linkage and prepare spatial gaze')
    p.add_argument('--config',default='configs/studies/rebecca_rq3.json');p.add_argument('--output')
    p=sub.add_parser('ismini-rq3-phase4',help='Compare baseline and gaze prediction on held-out Ismini participants')
    p.add_argument('--config',default='configs/studies/ismini_rq3_phase4.json');p.add_argument('--output')
    p=sub.add_parser('ismini-rq3-phase35',help='Test B1 relative allocation on shared AOI visibility')
    p.add_argument('--config',default='configs/studies/ismini_rq3_phase35.json');p.add_argument('--output')
    p=sub.add_parser('ismini-rq3-phase3',help='Estimate within-Ismini gaze and immediate recall associations')
    p.add_argument('--config',default='configs/studies/ismini_rq3_phase3.json');p.add_argument('--output')
    p=sub.add_parser('ismini-rq3-prepare',help='Link sealed Ismini learning features and recall without fitting models')
    p.add_argument('--config',default='configs/studies/ismini_rq3.json');p.add_argument('--output')
    p=sub.add_parser('ismini-aoi-matched-ability',help='Compare Mixed dwell in fixed MRT/VSM pairs using frozen Phase 6 support')
    p.add_argument('--output')
    p=sub.add_parser('ismini-aoi-phase6',help='Measure AOI robustness or fit supported Mixed dwell contrasts')
    p.add_argument('--config',default='configs/studies/ismini_aoi_phase6.json')
    p.add_argument('--measurement',help='Completed measurement run. Omit to create measurement evidence.')
    p.add_argument('--output')
    p=sub.add_parser('ismini-aoi-phase5',help='Review frozen Mixed AOI dwell descriptively')
    p.add_argument('--output')
    p=sub.add_parser('ismini-aoi-phase4',help='Generate full Mixed AOI dwell and quality ledgers')
    p.add_argument('--output')
    p=sub.add_parser('ismini-aoi-coarse',help='Documented source-based coarse-state measurement refinement; no models')
    p.add_argument('--source',required=True);p.add_argument('--output')
    p=sub.add_parser('ismini-aoi-pilot',help='AOI phases1-3 and rendering-transfer audit; no full cohort or models')
    p.add_argument('--config',default='configs/studies/ismini_aoi_pilot.json');p.add_argument('--output')
    p=sub.add_parser('ismini-aoi-definitions',help='Inspect supplied AOI geometry and historical statistics; no gaze metrics')
    p.add_argument('--output')
    p=sub.add_parser('ismini-aoi-audit',help='Read-only native/export AOI availability and stimulus-timing audit; no metrics')
    p.add_argument('--output')
    p=sub.add_parser('rq2-performance',help='Bounded source-linked Ismini RQ2 immediate route-recall branch')
    p.add_argument('--config',default='configs/studies/ismini_rq2_performance.json');p.add_argument('--output')
    p=sub.add_parser('rq2-ability',help='Ismini RQ2 A-D common-support assessment and reused-model contrasts')
    p.add_argument('--config',default='configs/studies/ismini_rq2.json');p.add_argument('--output')
    p=sub.add_parser('gaze-player',help='Prepare or launch the read-only Ismini Matplotlib gaze player')
    p.add_argument('--prepare',action='store_true');p.add_argument('--output');p.add_argument('--from-run');p.add_argument('--smoke',action='store_true')
    for command in ['inspect','validate','recover','reconstruct','quality','visualize']:
        p=sub.add_parser(command);p.add_argument('--study',choices=['ismini','tobias','rebecca','all'],required=True)
        p.add_argument('--recording',action='append');p.add_argument('--limit',type=int);p.add_argument('--output')
        if command=='validate':p.add_argument('--reference',action='store_true');p.add_argument('--reference-only',action='store_true');p.add_argument('--reference-limit',type=int)
        if command=='recover':p.add_argument('--resume')
        if command=='visualize':p.add_argument('--from-run',required=True)
    p=sub.add_parser('verify');p.add_argument('--baseline',default='docs/migration/2026-11-06/baseline.json');p.add_argument('--full',action='store_true');p.add_argument('--output')
    p=sub.add_parser('diagram');p.add_argument('--output');p.add_argument('--tools',default='configs/tools.local.json')
    p=sub.add_parser('rq1-temporal-figures',help='Append missing temporal baseline figure families from frozen tables, without models')
    p.add_argument('--from-run',required=True);p.add_argument('--output')
    p=sub.add_parser('rq1-consolidate',help='Four-metric synthesis and source-linked participant visualizations; no new fits')
    p.add_argument('--config',default='configs/studies/ismini_rq1_consolidation.json');p.add_argument('--output')
    p=sub.add_parser('rq1-fixation-audit',help='Phase5 v3: validate mean fixation duration before conditional modeling')
    p.add_argument('--config',default='configs/studies/ismini_rq1_fixation.json');p.add_argument('--output')
    p=sub.add_parser('rq1-fixation-phase5',help='Gated full-cohort mean fixation duration and matched association supplement')
    p.add_argument('--config',default='configs/studies/ismini_rq1_fixation_phase5.json');p.add_argument('--output')
    p=sub.add_parser('rq1-temporal-phase5',help='Complete temporal RMS ledger and Phase5 association supplement; all episodes retained')
    p.add_argument('--config',default='configs/studies/ismini_rq1_temporal.json');p.add_argument('--output')
    p=sub.add_parser('rq1-event-gates-unfiltered',help='Single raw Gate1/2 diagnostic without validity, screen or episode coverage selection')
    p.add_argument('--config',default='configs/studies/ismini_rq1_events_unfiltered.json');p.add_argument('--output')
    p=sub.add_parser('rq1-event-gates',help='Phase 5.2 Gates 1/2: event-reference validation and temporal feasibility, no association models')
    p.add_argument('--config',default='configs/studies/ismini_rq1_events.json');p.add_argument('--output')
    p=sub.add_parser('rq1-phase5',help='Frozen-feature Strict/Flexible repeated-observation association modeling')
    p.add_argument('--config',default='configs/studies/ismini_rq1_phase5.json');p.add_argument('--output')
    p=sub.add_parser('rq1-phase4',help='Parallel Strict/Flexible full descriptive analysis; no inferential models')
    p.add_argument('--config',default='configs/studies/ismini_rq1_phase4.json');p.add_argument('--output')
    p=sub.add_parser('rq1-features',help='Phase 3 candidate spatial-feature validation on all linked Ismini learning episodes')
    p.add_argument('--config',default='configs/studies/ismini_rq1_features.json');p.add_argument('--output')
    p=sub.add_parser('rq1-prepare',help='Ismini supplied-score import and joint support, without gaze features or models')
    p.add_argument('--config',default='configs/studies/ismini_rq1.json');p.add_argument('--output')
    p=sub.add_parser('source-integrate',help='Copy reviewed supplied-score handover sources without scoring or joining')
    p.add_argument('--config',default='configs/studies/ismini_handover.json');p.add_argument('--output')
    p=sub.add_parser('survey-integrate',help='Preserve, audit and link SurveyMonkey responses without scoring')
    p.add_argument('--study',choices=['ismini','tobias','rebecca','all'],default='all')
    p.add_argument('--archive',default='SurveyMonkey_Fernando_January2021.zip');p.add_argument('--output')
    args=parser.parse_args(argv);root=root_path(args.root)
    if args.command=='gaze-followup':
        from ip8.analysis.gaze_followup import run
        cfg=load_json(root/args.config)
        out=new_run(root,'ismini+rebecca',args.command,args.output)
        try:
            write_json(out/'protocol.json',cfg)
            result=run(root,out,cfg);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='gaze-metrics-stage-b':
        from ip8.analysis.gaze_metrics_stage_b import run
        cfg=load_json(root/args.config)
        out=new_run(root,'ismini+rebecca',args.command,args.output)
        try:
            write_json(out/'protocol.json',cfg)
            result=run(root,out,cfg);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='gaze-metrics-stage-a':
        from ip8.analysis.gaze_metrics_stage_a import run
        cfg=load_json(root/args.config)
        out=new_run(root,'ismini+rebecca',args.command+'-'+args.component,args.output)
        try:
            write_json(out/'protocol.json',{**cfg,'component':args.component})
            result=run(root,out,cfg,args.component);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='ismini-aoi-realistic':
        from ip8.analysis.aoi_realistic import run
        cfg=load_json(root/args.config)
        out=new_run(root,'ismini',args.command,args.output)
        try:
            write_json(out/'protocol.json',cfg)
            result=run(root,out,cfg);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='rebecca-rq3-recognition':
        from ip8.analysis.rebecca_rq3_recognition import run
        cfg=load_json(root/args.config)
        out=new_run(root,'rebecca',args.command,args.output)
        try:
            write_json(out/'protocol.json',cfg)
            result=run(root,out,cfg);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='rebecca-rq3-age':
        from ip8.analysis.rebecca_rq3_age import run
        cfg=load_json(root/args.config)
        out=new_run(root,'rebecca',args.command,args.output)
        try:
            write_json(out/'protocol.json',cfg)
            result=run(root,out,cfg);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='rebecca-rq3-phase4':
        from ip8.analysis.rebecca_rq3_phase4 import run
        cfg=load_json(root/args.config)
        out=new_run(root,'rebecca',args.command,args.output)
        try:
            write_json(out/'protocol.json',cfg)
            result=run(root,out,cfg);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='rebecca-rq3-phase35':
        from ip8.analysis import rebecca_rq3_phase35 as extension
        cfg=load_json(root/args.config)
        out=new_run(root,'rebecca',args.command,args.output)
        try:
            write_json(out/'protocol.json',cfg)
            result=extension.model(root,out,cfg,root/args.validated) if args.validated else extension.validate(root,out,cfg)
            finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='rebecca-rq3-phase3':
        from ip8.analysis.rebecca_rq3_phase3 import run
        cfg=load_json(root/args.config)
        out=new_run(root,'rebecca',args.command,args.output)
        try:
            write_json(out/'protocol.json',cfg)
            result=run(root,out,cfg);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='rebecca-rq3-quality-audit':
        from ip8.analysis.rebecca_rq3_phase3 import audit
        cfg=load_json(root/args.config)
        out=new_run(root,'rebecca',args.command,args.output)
        try:
            result=audit(root,out,cfg);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='rebecca-rq3-prepare':
        from ip8.analysis.rebecca_rq3_prepare import run
        cfg=load_json(root/args.config)
        out=new_run(root,'rebecca',args.command,args.output)
        try:
            write_json(out/'protocol.json',cfg)
            result=run(root,out,cfg);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='ismini-rq3-phase4':
        from ip8.analysis.rq3_phase4 import run
        cfg=load_json(root/args.config)
        out=new_run(root,'ismini',args.command,args.output)
        try:
            write_json(out/'protocol.json',cfg)
            result=run(root,out,cfg);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='ismini-rq3-phase35':
        from ip8.analysis.rq3_phase35 import run
        cfg=load_json(root/args.config)
        out=new_run(root,'ismini',args.command,args.output)
        try:
            write_json(out/'protocol.json',cfg)
            result=run(root,out,cfg);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='ismini-rq3-phase3':
        from ip8.analysis.rq3_phase3 import run
        cfg=load_json(root/args.config)
        out=new_run(root,'ismini',args.command,args.output)
        try:
            write_json(out/'protocol.json',cfg)
            result=run(root,out,cfg);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='ismini-rq3-prepare':
        from ip8.analysis.rq3_prepare import run
        cfg=load_json(root/args.config)
        out=new_run(root,'ismini',args.command,args.output)
        try:
            write_json(out/'protocol.json',cfg)
            result=run(root,out,cfg);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='ismini-aoi-matched-ability':
        from ip8.analysis.aoi_matched import run
        out=new_run(root,'ismini',args.command,args.output)
        try:
            result=run(root,out);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='ismini-aoi-phase6':
        from ip8.provenance.store import sha256
        config=root/args.config
        cfg=load_json(config)
        out=new_run(root,'ismini',args.command,args.output)
        try:
            write_json(out/'protocol.json',cfg)
            if args.measurement:
                from ip8.analysis.aoi_phase6 import run
                source=root/args.measurement
                manifest=load_json(source/'run.json')
                if (manifest['outputs'].get('protocol.json')!=sha256(source/'protocol.json')
                    or load_json(source/'protocol.json')!=cfg):
                    raise ValueError('Model protocol differs from sealed measurement protocol')
                result=run(root,out,cfg,source)
            else:
                from ip8.analysis.aoi_phase6_measurement import run
                result={'rows':len(run(root,out,cfg))}
            finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='ismini-aoi-phase5':
        from ip8.analysis.aoi_phase5 import run
        out=new_run(root,'ismini',args.command,args.output)
        try:
            result=run(root,out);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='ismini-aoi-phase4':
        from ip8.analysis.aoi_phase4 import run
        out=new_run(root,'ismini',args.command,args.output)
        try:
            result=run(root,out);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='ismini-aoi-coarse':
        from ip8.analysis.aoi_coarse import run
        out=new_run(root,'ismini',args.command,args.output)
        try:
            result=run(root,root/args.source,out);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='ismini-aoi-pilot':
        from ip8.analysis.aoi_pilot import run
        out=new_run(root,'ismini',args.command,args.output)
        try:
            result=run(root,out,root/args.config);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='ismini-aoi-definitions':
        from ip8.analysis.aoi_definitions import run
        out=new_run(root,'ismini',args.command,args.output)
        try:
            result=run(root,out);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='ismini-aoi-audit':
        from ip8.analysis.aoi_feasibility import run
        out=new_run(root,'ismini',args.command,args.output)
        try:
            result=run(root,out);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='rq2-performance':
        from ip8.analysis.rq2_performance import run
        out=new_run(root,'ismini',args.command,args.output)
        try:
            result=run(root,out,root/args.config);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='rq2-ability':
        from ip8.analysis.rq2 import run
        out=new_run(root,'ismini',args.command,args.output)
        try:
            result=run(root,out,root/args.config);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='gaze-player':
        from ip8.visualization.gaze_player import prepare,launch
        if args.prepare:
            print(prepare(root,args.output));return
        if not args.from_run:parser.error('gaze-player requires --from-run or --prepare')
        from ip8.visualization.gaze_player_browser import launch_browser
        result=launch_browser(root/args.from_run,smoke=args.smoke)
        if result:print(json.dumps(result))
        return
    if args.command=='rq1-consolidate':
        from ip8.analysis.rq1_consolidation import run
        out=new_run(root,'ismini',args.command,args.output)
        try:
            result=run(root,out,root/args.config);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='rq1-fixation-phase5':
        from ip8.analysis.fixation_phase5 import run
        out=new_run(root,'ismini',args.command,args.output)
        try:
            result=run(root,out,root/args.config);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='rq1-fixation-audit':
        from ip8.analysis.fixation_audit import run
        out=new_run(root,'ismini',args.command,args.output)
        try:
            result=run(root,out,root/args.config);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='rq1-temporal-figures':
        from ip8.pipelines.temporal_figures import run
        out=new_run(root,'ismini',args.command,args.output)
        try:
            result=run(root,out,root/args.from_run);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'new_model_fits':False}));return
    if args.command=='rq1-temporal-phase5':
        from ip8.analysis.temporal_phase5 import run
        out=new_run(root,'ismini',args.command,args.output)
        try:
            result=run(root,out,root/args.config);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'other_RQs_started':False}));return
    if args.command=='rq1-event-gates-unfiltered':
        from ip8.analysis.event_unfiltered import run
        out=new_run(root,'ismini',args.command,args.output)
        try:
            result=run(root,out,root/args.config);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'new_models':False}));return
    if args.command=='rq1-event-gates':
        from ip8.pipelines.event_gates import execute
        out=new_run(root,'ismini',args.command,args.output)
        try:
            result=execute(root,out,root/args.config);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'historical_event_equivalence_certified':False}));return
    if args.command=='rq1-phase5':
        from ip8.analysis.phase5 import run
        out=new_run(root,'ismini',args.command,args.output)
        try:
            result=run(root,out,root/args.config);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='rq1-phase4':
        from ip8.analysis.phase4 import run
        out=new_run(root,'ismini',args.command,args.output)
        try:
            result=run(root,out,root/args.config);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='rq1-features':
        from ip8.analysis.feature_validation import validate
        out=new_run(root,'ismini',args.command,args.output)
        try:
            result=validate(root,out,root/args.config);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='rq1-prepare':
        from ip8.analysis.rq1 import prepare
        out=new_run(root,'ismini',args.command,args.output)
        try:
            result=prepare(root,out,root/args.config);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='source-integrate':
        from ip8.surveys.handover import integrate
        config=load_json(root/args.config)
        out=new_run(root,config['study'],args.command,args.output)
        try:
            result=integrate(root,out,root/args.config);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'result':result}));return
    if args.command=='survey-integrate':
        from ip8.surveys.integration import integrate
        names=['ismini','tobias','rebecca'] if args.study=='all' else [args.study]
        archive=Path(args.archive)
        if not archive.is_absolute():archive=root/archive
        out=new_run(root,args.study,args.command,args.output)
        try:
            result=integrate(root,archive,names,out);finish_run(out,result)
        except Exception as exc:
            finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out),'studies':[
            {'study':s['study'],'submissions':s['source_submissions'],'people':s['primary_people_with_any_source_response']}
            for s in result['studies']]}));return
    if args.command=='diagram':
        from ip8.visualization.graphviz import render,lineage
        out=new_run(root,'all','diagram',args.output)
        try:
            files=render(lineage([Study(root,name).catalog() for name in ['ismini','tobias','rebecca']]),out/'source_lineage',load_json(root/args.tools));finish_run(out,files)
        except Exception as exc:finish_run(out,{'error':str(exc)},'failed');raise
        print(json.dumps({'status':'complete','output':str(out)}));return
    if args.command=='verify':
        result=verify_baseline(root,root/args.baseline,args.full)
        if args.output:
            out=new_run(root,'all','verify',args.output);write_json(out/'verification.json',result);finish_run(out,result,'complete' if result['passed'] else 'failed')
        print(json.dumps({k:v for k,v in result.items() if k not in ['changed','added']}))
        if not result['passed']:raise SystemExit(2)
        return
    names=['ismini','tobias','rebecca'] if args.study=='all' else [args.study]
    if args.recording and len(names)>1:parser.error('Use recording selectors with one study at a time')
    if args.limit is not None and args.limit<1:parser.error('--limit must be positive')
    if getattr(args,'resume',None):
        out=Path(args.resume).resolve()
        if not out.is_relative_to((root/'runs').resolve()):raise ValueError('Resume path must be under runs')
        old=load_json(out/'run.json')
        if old['command']!='recover' or old['study']!=args.study or old['package_sha256']!=code_digest():raise ValueError('Resume run/code mismatch')
    else:out=new_run(root,args.study,args.command,args.output)
    try:
        groups=[];allrows=[];partitions=[]
        for name in names:
            study=Study(root,name);records=study.recordings(args.recording)
            if args.limit:records=records[:args.limit]
            source=study.provenance();source['selected_recordings']=[r.alias for r in records];write_json(out/(name+'_inputs.json'),source)
            if getattr(args,'resume',None) and old.get('inputs',{}).get(name)!=source:raise ValueError('Resume selection/configuration/source manifest mismatch')
            current=load_json(out/'run.json');current.setdefault('inputs',{})[name]=source;write_json(out/'run.json',current)
            if args.command=='inspect':groups.append(study.catalog())
            elif args.command=='validate':
                from ip8.validation.native import compare_record
                rows=[]
                for i,r in enumerate([] if args.reference_only else records,1):
                    rows.append(compare_record(r))
                    if i%25==0:print(json.dumps({'study':name,'validated':i}),flush=True)
                write_json(out/(name+'_native_validation.json'),rows)
                external=None
                if args.reference or args.reference_only:
                    from ip8.validation.reference import validate_exports
                    external=validate_exports(study,records,args.reference_limit,lambda x:print(json.dumps(x),flush=True));write_json(out/(name+'_reference_validation.json'),external)
                    if not external['passed']:raise ValueError('External regression failed; see reference report')
                groups.append({'study':name,'recordings':len(rows),'samples':sum(x['samples'] for x in rows),'passed':True,'external_checked':external is not None,
                    'external_recordings':len(external['recordings']) if external else 0,'external_samples':sum(r['samples'] for r in external['recordings']) if external else 0})
            elif args.command=='recover':
                from ip8.decoders.recovery import recover_record
                rows=[];directory=out/name/'samples';pilot=min(8,len(records))
                for i,r in enumerate(records,1):
                    rows.append(recover_record(r,directory))
                    write_json(out/(name+'_recovery.json'),{'records':rows,'pilot_passed':i>=pilot,'selected':len(records)})
                    print(json.dumps({'study':name,'recovered':i,'pilot_passed':i>=pilot}),flush=True)
                groups.append({'study':name,'recordings':len(rows),'samples':sum(x['samples'] for x in rows),'pilot_passed':True})
            elif args.command=='reconstruct':
                from ip8.experiments.intervals import canonical_intervals,write_intervals,metadata_sources
                rows=canonical_intervals(study,records);partitions.extend(rows);write_intervals(out/(name+'_intervals.parquet'),rows)
                from ip8.validation.intervals import validate_partitions
                write_json(out/(name+'_interval_regression.json'),validate_partitions(study,records,rows))
                write_json(out/(name+'_metadata_sources.json'),metadata_sources(study));groups.append({'study':name,'intervals':len(rows),'samples':sum(x['samples'] for x in rows)})
            elif args.command=='quality':
                from ip8.analysis.quality import summarize_record,compare_historical
                rows=[]
                for i,r in enumerate(records,1):
                    rows.append(summarize_record(r,study.config['gap_markers_us']))
                    if i%25==0:print(json.dumps({'study':name,'quality_assessed':i}),flush=True)
                checks=compare_historical(study,rows);write_json(out/(name+'_quality_regression.json'),checks)
                if not all(x['passed'] for x in checks):raise ValueError('Quality differs from historical definitions; inspect regression report')
                allrows.extend(rows);groups.append({'study':name,'recordings':len(rows),'samples':sum(x['samples'] for x in rows),'historical_counts_equal':True})
        if args.command=='visualize':
            import pyarrow.parquet as pq
            from ip8.visualization.plots import availability,timeline
            prior=Path(args.from_run).resolve();source=load_json(prior/'run.json')
            if source['status']!='complete':raise ValueError('Visualization input run is incomplete')
            if (prior/'recording_quality.json').exists():
                rows=[r for r in load_json(prior/'recording_quality.json') if r['study'] in names];availability(rows,out/'availability');groups.append({'figure':'availability','recordings':len(rows)})
            else:
                for name in names:
                    rows=pq.read_table(prior/(name+'_intervals.parquet')).to_pylist();timeline(rows,out/(name+'_timeline'));groups.append({'figure':'timeline','study':name,'intervals':len(rows)})
            write_json(out/'figure_source.json',{'input_run':str(prior),'input_manifest':source})
        if allrows:write_json(out/'recording_quality.json',allrows);write_csv(out/'recording_quality.csv',allrows)
        result={'command':args.command,'studies':groups};write_json(out/'summary.json',result);finish_run(out,result)
        print(json.dumps({'status':'complete','output':str(out),'results':groups}))
    except Exception as exc:
        finish_run(out,{'error':str(exc)},'failed');raise


if __name__=='__main__':main()
