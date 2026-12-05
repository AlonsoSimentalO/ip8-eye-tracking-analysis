"""Verify the seals, within-episode comparisons and score reconciliation."""

import argparse

import numpy as np
import pandas as pd

from ip8.cli import root_path
from ip8.analysis.gaze_followup_ismini import age_models
from ip8.analysis.rebecca_rq3_phase3 import save_table
from ip8.io.tables import load_json, write_json
from ip8.provenance.store import finish_run, new_run, sha256


def verify(root, release):
    m = load_json(release / 'run.json')
    assert m['status'] == 'complete'
    inputs = load_json(release / 'sources.json')
    for folder, members in [(root, inputs), (release, m['outputs'])]:
        for name, expected in members.items():
            if sha256(folder / name)!=expected:
                raise ValueError(f'Source or output hash changed: {name}')

    def read(name):
        return pd.read_parquet(release / (name+'.parquet'))

    cfg = load_json(release / 'protocol.json')
    windows = read('turn_window_features')
    key = ['media_interval_id','item']
    assert windows.groupby(key).size().eq(8).all()
    assert not windows.duplicated([*key,'shift_s','policy']).any()
    assert windows.groupby(key).correct.nunique().eq(1).all()
    labels = windows.drop_duplicates(key)
    assert len(labels)==1127 and labels.groupby('media_interval_id').size().eq(7).all()
    expected = pd.read_parquet(root / cfg['prepared'] / 'learning_episodes.parquet').query('policy=="Strict" and condition=="M"')
    expected = expected.set_index('media_interval_id').turn_recall.sort_index()
    pd.testing.assert_series_equal(labels.groupby('media_interval_id').correct.sum().sort_index(),expected,
                                   check_names=False,check_dtype=False)
    for name in ('pupil_matches','pupil_approach_pairs'):
        pairs = read(name)
        np.testing.assert_allclose(pairs.pupil_difference_mm,
                                   pairs.pupil_change_at_entry_mm-pairs.pupil_change_at_control_mm,atol=1e-10)
        assert pairs.minimum_support.ge(cfg['pupil']['minimum_window_support']).all()
        assert pairs.groupby(['media_interval_id','policy','target']).control_s.apply(lambda x:x.is_unique).all()
    prompts = read('question_to_video')
    assert len(prompts)==14 and len(prompts[['stimulus','item']].drop_duplicates())==14
    assert prompts.normalized_similarity.gt(prompts.best_similarity_outside_2s+.05).all()
    assert prompts.de_prompt_similarity.ge(.95).all()
    rec = read('rebecca_recognition_diagnostics')
    assert rec.groupby('policy')[['routes','people','trials']].nunique().eq(1).all().all()
    facade = read('facade_approach_ledgers')
    assert len(facade)==322 and facade.groupby('media_interval_id').size().eq(2).all()
    assert facade.dwell_fraction.dropna().between(0,1).all()
    assert (facade.observed_seconds <= facade.visible_seconds+1e-10).all()
    assert set(facade[['stimulus','aoi_name','item']].itertuples(index=False,name=None))=={('P1M','B6',5),('P2M','B1',2)}
    return {'source_hashes':len(inputs),'output_hashes':len(m['outputs']),
            'linked_immediate_totals_reproduced':len(expected),'unique_scored_items':len(labels),
            'time_pupil_differences_reproduced':len(read('pupil_matches'))+len(read('pupil_approach_pairs')),
            'matched_recognition_models':len(rec),'façade_window_rows_checked':len(facade)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    root=root_path()
    out=new_run(root,'ismini+rebecca','verify-gaze-followup',args.output)
    try:
        result=verify(root,root/args.release)
        source=root/args.release
        cfg=load_json(source/'protocol.json')
        pairs=pd.read_parquet(root/cfg['realistic_aoi']/'paired_measurements.parquet')
        mixed=pd.read_parquet(root/cfg['prepared']/'aoi_dwell.parquet').query(
            'aoi_id in ["P1M:B6","P2M:B1"] and technical_base')
        facade=pd.read_parquet(source/'facade_approach_ledgers.parquet').query('turn_recall in [6,7]')
        comparison,_=age_models(pairs,mixed,facade)
        local=comparison[comparison.source.str.endswith('local_approach')]
        save_table(out,'facade_common_score_sensitivity',local)
        write_json(out/'verification.json',result)
        finish_run(out,result)
    except Exception as exc:
        finish_run(out,{'error':str(exc)},'failed')
        raise
    print(result)


if __name__=='__main__':
    main()
