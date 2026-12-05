"""Temporal definitions, moment reconstruction and source-retention contracts."""
import unittest
import numpy as np
from ip8.features.temporal import ledger,assemble,change,rms_from_moments,moment_row
from ip8.features.spatial import support_weights,fuse,spatial_values
from ip8.analysis.temporal_phase5 import eligibility


class TemporalContracts(unittest.TestCase):
    def test_all_validity_strata_retained_then_views_reconstructed(self):
        n=120;t=np.arange(n)*3333
        data={'recording_time_us':t,'gaze_left_x_mm':np.linspace(10,90,n),'gaze_left_y_mm':np.full(n,40.),
              'gaze_right_x_mm':np.linspace(20,100,n),'gaze_right_y_mm':np.full(n,60.),
              'validity_left':np.tile([0,0,1,4],30),'validity_right':np.tile([0,4,3,4],30)}
        # Invalid values remain in the all-domain ledger instead of disappearing.
        data['gaze_left_x_mm'][data['validity_left']==4]=500
        for key in ['gaze_left_x_mm','gaze_left_y_mm','gaze_right_x_mm','gaze_right_y_mm']:
            data[key]=data[key].astype(np.float32)
        geometry={'tracking_width_mm':100,'tracking_height_mm':100}
        weights,_=support_weights(t,0,n*3333)
        rows=ledger(data,geometry,0,n*3333,weights,[1,10])
        self.assertTrue(any(r['validity_left']==4 and r['domain']=='all' and r['weight_us']>0 for r in rows))
        self.assertEqual(sum(r['source_overlap_rows'] for r in rows if r['bins']==1 and r['projection']=='both' and r['domain']=='all'),n)
        for maximum in [0,1]:
            xy,_,screen,_,_=fuse(data,geometry,maximum)
            expected=spatial_values(xy,screen,weights)['rms_spatial_dispersion']
            self.assertAlmostEqual(assemble(rows,1,maximum)[0]['rms'],expected,places=12)

    def test_weighted_moments_agree_with_direct_centered_rms(self):
        rng=np.random.default_rng(381);x=rng.random((70,2));w=rng.random(70)
        expected=np.sqrt(np.average(np.sum((x-np.average(x,axis=0,weights=w))**2,axis=1),weights=w))
        actual=rms_from_moments([moment_row(x[:25],w[:25]),moment_row(x[25:],w[25:])])
        self.assertAlmostEqual(expected,actual,places=13)

    def test_signed_early_late_definition_and_no_missing_imputation(self):
        bins=[{'rms':float(i)} for i in range(10)]
        self.assertEqual(change(bins),7.)
        bins[0]['rms']=None;self.assertIsNone(change(bins))

    def test_temporal_support_is_analytical_gate_not_generation_deletion(self):
        bins=[{'rms':.1,'support_percent':80} for _ in range(10)]
        self.assertTrue(eligibility(True,bins,80)[0])
        bins[0]['support_percent']=79.99
        self.assertFalse(eligibility(True,bins,80)[0])
        self.assertTrue(eligibility(True,bins,50)[0])
        self.assertFalse(eligibility(False,bins,50)[0])
        self.assertEqual(len(bins),10)


if __name__=='__main__':unittest.main()
