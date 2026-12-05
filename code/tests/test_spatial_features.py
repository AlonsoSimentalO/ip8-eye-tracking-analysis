"""Known spatial and temporal cases, independent of experimental age effects."""
import unittest
import numpy as np
from ip8.features.spatial import fuse,spatial_values,support_weights,temporal_support


class SpatialContracts(unittest.TestCase):
    def test_constant_and_two_opposite_corners(self):
        xy=np.array([[.5,.5],[.5,.5]])
        self.assertEqual(spatial_values(xy,np.ones(2,dtype=bool),np.ones(2))['rms_spatial_dispersion'],0)
        xy=np.array([[0.,0.],[1.,1.]])
        result=spatial_values(xy,np.ones(2,dtype=bool),np.ones(2))
        self.assertAlmostEqual(result['rms_spatial_dispersion'],np.sqrt(.5))
        self.assertAlmostEqual(result['normalized_grid_entropy'],.25)

    def test_time_weights_change_distribution_without_making_samples(self):
        xy=np.array([[0.,0.],[1.,1.]])
        result=spatial_values(xy,np.ones(2,dtype=bool),np.array([3.,1.]))
        self.assertAlmostEqual(result['rms_spatial_dispersion'],np.sqrt(.375))
        self.assertIsNone(spatial_values(xy,np.zeros(2,dtype=bool),np.ones(2))['normalized_grid_entropy'])

    def test_eligible_eye_fusion_and_offscreen_preservation(self):
        d={'gaze_left_x_mm':np.array([0.,100.,200.]),'gaze_right_x_mm':np.array([100.,0.,200.]),
           'gaze_left_y_mm':np.array([0.,100.,50.]),'gaze_right_y_mm':np.array([100.,0.,50.]),
           'validity_left':np.array([0,4,0]),'validity_right':np.array([0,0,0])}
        xy,valid,screen,mask,_=fuse(d,{'tracking_width_mm':100,'tracking_height_mm':100})
        np.testing.assert_allclose(xy,[[.5,.5],[0,1],[2,.5]])
        self.assertEqual(mask.tolist(),[3,2,3]);self.assertEqual(screen.tolist(),[True,True,False])
        self.assertTrue(valid.all())

    def test_large_timestamp_gap_remains_unsupported(self):
        t=np.array([0,3000,6000,30000,33000],dtype=np.int64)
        weights,period=support_weights(t,0,36000)
        self.assertEqual(period,3000)
        np.testing.assert_allclose(weights,[3000]*5)
        bins,longest=temporal_support(t,weights,np.ones(5,dtype=bool),0,36000,6)
        self.assertAlmostEqual(longest,.021)
        self.assertAlmostEqual(sum(bins)*6000,sum(weights))
        self.assertEqual(bins[2],0)

    def test_geometry_and_monotonicity_contracts(self):
        with self.assertRaises(ValueError):support_weights(np.array([0,0]),0,100)
        with self.assertRaises(ValueError):support_weights(np.array([0,10]),1,100)
        with self.assertRaises(ValueError):spatial_values(np.array([[1.1,0]]),np.array([True]),np.ones(1))


if __name__=='__main__':unittest.main()
