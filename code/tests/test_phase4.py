"""Support-policy boundary, legacy eye assignment and descriptive-unit checks."""
import unittest
import numpy as np
from ip8.analysis.phase4 import eligible,rank_correlation
from ip8.features.spatial import fuse


class Phase4Contracts(unittest.TestCase):
    def test_policy_requires_both_boundaries_and_includes_exact_boundary(self):
        strict={'overall_percent':80,'bin_minimum_percent':50}
        flex={'overall_percent':50,'bin_minimum_percent':30}
        self.assertTrue(eligible(80,50,strict))
        self.assertFalse(eligible(99,49.99,strict))
        self.assertFalse(eligible(79.99,90,strict))
        self.assertTrue(eligible(50,30,flex))
        self.assertFalse(eligible(60,29.99,flex))
        self.assertIs(type(eligible(np.float64(80),np.float64(50),strict)),bool)

    def test_code1_eye_is_never_averaged_with_code3_partner(self):
        d={'validity_left':np.array([1,3,2]),'validity_right':np.array([3,1,2]),
           'gaze_left_x_mm':np.array([10.,90.,10.]),'gaze_right_x_mm':np.array([90.,10.,90.]),
           'gaze_left_y_mm':np.array([10.,90.,10.]),'gaze_right_y_mm':np.array([90.,10.,90.])}
        geometry={'tracking_width_mm':100,'tracking_height_mm':100}
        xy,valid,screen,mask,_=fuse(d,geometry,1)
        np.testing.assert_allclose(xy[:2],[[.1,.9],[.1,.9]])
        self.assertEqual(mask.tolist(),[1,2,0]);self.assertEqual(valid.tolist(),[True,True,False])
        self.assertFalse(fuse(d,geometry,0)[1].any())

    def test_descriptive_rank_statistic_has_ties_and_no_inference(self):
        self.assertAlmostEqual(rank_correlation([1,1,3,4],[4,4,2,1]),-1)
        self.assertIsNone(rank_correlation([1,1,1],[2,3,4]))
        self.assertIsNone(rank_correlation([1,2],[2,1]))


if __name__=='__main__':unittest.main()
