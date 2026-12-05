"""No-quality-filter policy must really include invalid and off-screen values."""
import unittest
import numpy as np
from ip8.features.raw_diagnostics import raw_projection,raw_rms
from ip8.features.events import angle


class RawEventContracts(unittest.TestCase):
    def test_invalid_eye_and_offscreen_values_are_included(self):
        data={'gaze_left_x_mm':np.array([20.,200.]),'gaze_left_y_mm':np.array([30.,-100.]),
              'gaze_right_x_mm':np.array([-20.,400.]),'gaze_right_y_mm':np.array([10.,-100.]),
              'candidate_eye_positions':np.tile([0,0,-1,0,0,-1.],(2,1)),
              'validity_left':np.array([0,4]),'validity_right':np.array([4,4])}
        mm,eye,good,state,xy,n=raw_projection(data,{'tracking_width_mm':100,'tracking_height_mm':100})
        np.testing.assert_array_equal(good,[True,True]);np.testing.assert_allclose(mm[:,0],[0,300])
        np.testing.assert_allclose(xy[1],[3,2]);np.testing.assert_array_equal(n,[2,2])
        np.testing.assert_array_equal(state,[1,1]);self.assertEqual(eye[0,2],-1)

    def test_unbounded_rms_does_not_clip_raw_coordinates(self):
        self.assertEqual(raw_rms(np.array([[-2.,0],[2.,0]]),np.ones(2)),2.)
        self.assertIsNone(raw_rms(np.full((2,2),np.nan),np.ones(2)))

    def test_zero_ray_is_undefined_not_90_degrees(self):
        self.assertTrue(np.isnan(angle(np.zeros(3),np.ones(3))))

    def test_existing_validity0_reference_labels_are_unchanged(self):
        from pathlib import Path
        from ip8.io.tables import load_json
        from ip8.features.events import projection,classify
        root=Path(__file__).resolve().parents[2]
        base=root/'runs/2026-11-16_ismini_rq1_phase5_v2_gates1_2'
        meta=load_json(base/'references/reference_manifest.json')['segments'][0]
        with np.load(base/'references'/meta['file']) as z:data={k:z[k] for k in z.files}
        gaze,eye,mask,state,_=projection(data,meta['geometry'],0)
        labels,_,_,_=classify(data['recording_time_us'],gaze,eye,mask,state)
        filename=meta['part']+'_'+meta['recording_alias']+'_Strict_IVT_default_conservative.npz'
        with np.load(base/'reference_predictions'/filename) as old:
            np.testing.assert_array_equal(labels,old['labels'])


if __name__=='__main__':unittest.main()
