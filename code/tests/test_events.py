"""Continuity, exact reference IDs, overlap matching and event geometry contracts."""
import unittest
import numpy as np
from ip8.features.events import continuity,angle,classify
from ip8.validation.event_metrics import reference_events,compare


class EventContracts(unittest.TestCase):
    def test_spans_break_at_invalid_eye_switch_and_time_gap(self):
        t=np.array([0,3333,6666,9999,13332,16665,30000,33333])
        mask=np.array([1,1,0,1,1,1,1,1],bool);eyes=np.array([3,3,0,3,1,1,1,1])
        self.assertEqual(continuity(t,mask,eyes),[(0,2),(3,4),(4,6),(6,8)])

    def test_angular_rays_not_normalized_euclidean_degrees(self):
        self.assertAlmostEqual(float(angle(np.array([0.,0.,-1.]),np.array([1.,0.,-1.]))),45.)

    def test_known_fixations_and_gap_not_bridged_by_merge(self):
        t=np.arange(180,dtype=np.int64)*3333
        gaze=np.zeros((180,3));eye=np.tile([0.,0.,1000.],(180,1))
        mask=np.ones(180,bool);mask[80:100]=False;eyes=np.full(180,3)
        labels,events,_,_=classify(t,gaze,eye,mask,eyes)
        self.assertEqual(len([r for r in events if r['type']==1]),2)
        self.assertFalse(labels[80:100].any())
        self.assertTrue(all(not(r['start']<80 and r['stop']>100) for r in events))

    def test_exact_overlap_unique_event_matching(self):
        t=np.arange(100)*3333;labels=np.r_[np.ones(60),np.full(10,2),np.zeros(30)].astype(np.int8)
        events=[{'start':0,'stop':60,'type':1,'duration_ms':196.647,'censored':True,'reference_index':1},
                {'start':60,'stop':70,'type':2,'duration_ms':29.997,'censored':False,'reference_index':2}]
        metrics,matches=compare(labels,events,labels,events,t,np.ones(100,bool))
        self.assertEqual(metrics['all_row_agreement'],1.)
        self.assertEqual(metrics['fixation_event_recall'],1.)
        self.assertEqual(metrics['saccade_event_precision'],1.)
        self.assertEqual(len(matches),2)

    def test_reference_boundary_is_censored_by_export_duration(self):
        data={'recording_time_us':np.arange(10)*3333,'type':np.ones(10,int),
              'FixationIndex':np.ones(10),'SaccadeIndex':np.full(10,np.nan),
              'GazeEventDuration':np.full(10,200.)}
        events=reference_events(data)
        self.assertEqual(len(events),1);self.assertTrue(events[0]['censored'])

    def test_undefined_precision_stays_null_and_zero_recall_stays_zero(self):
        import pandas as pd
        from ip8.analysis.event_gate_report import records
        rows=records(pd.DataFrame([{'precision':np.nan,'recall':0.}]))
        self.assertIsNone(rows[0]['precision']);self.assertEqual(rows[0]['recall'],0.)


if __name__=='__main__':unittest.main()
