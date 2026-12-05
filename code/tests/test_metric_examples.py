"""Scientific visualization contracts: weights, transforms and non-cherry-picked selection."""
import unittest
import numpy as np
import pandas as pd
from ip8.validation.metric_examples import occupancy, movie_to_screen, select_triplets, payload


class MetricExampleTests(unittest.TestCase):
    def test_occupancy_uses_time_and_keeps_bottom_right_boundary(self):
        p = occupancy(np.array([[0., 0.], [1., 1.]]), np.ones(2, bool), np.array([1., 3.]))
        self.assertEqual(p[0, 0], .25)
        self.assertEqual(p[3, 3], .75)
        self.assertEqual(p.sum(), 1)

    def test_negative_movie_placement_is_not_full_frame_stretch(self):
        movie = {'X': -320, 'Y': -180, 'Width': 1920, 'Height': 1080, 'source_width': 1920, 'source_height': 1080}
        display = {'display_width_px': 1280, 'display_height_px': 720}
        actual = movie_to_screen([[320, 180], [1600, 900]], movie, display)
        np.testing.assert_allclose(actual, [[0, 0], [1, 1]])
        self.assertLess(movie_to_screen([[0, 0]], movie, display)[0, 0], 0)

    def test_triplets_keep_person_and_route_fixed(self):
        features = ['f1', 'f2', 'f3', 'f4']
        rows = []
        for age in ['Younger', 'Older']:
            for person, value in [('C1', 1), ('C2', 2), ('C3', 100)]:
                for condition in ['A', 'M', 'R']:
                    rows.append({'age_group': age, 'person_alias': age+person, 'condition': condition,
                                 'route': 'P1', 'all_four_eligible': True, 'overall_support_percent': 95,
                                 **dict.fromkeys(features, value)})
        selected, candidates, pool = select_triplets(pd.DataFrame(rows), features, 'P1')
        self.assertEqual(len(selected), 6)
        self.assertEqual(selected.groupby('age_group').person_alias.nunique().tolist(), [1, 1])
        self.assertEqual(set(selected.condition), {'A', 'M', 'R'})
        self.assertFalse(selected.person_alias.str.endswith('C3').any())
        self.assertTrue(selected.person_alias.str.endswith('C2').all())

    def test_event_mean_and_display_centroid_use_different_weights(self):
        t = np.arange(4)*1000
        xy = np.array([[0., 0.], [1., 0.], [0., 1.], [0., 1.]])
        events = [{'start': 0, 'stop': 2, 'start_time_us': 0, 'last_sample_time_us': 1000, 'duration_ms': 1., 'censored': False},
                  {'start': 2, 'stop': 4, 'start_time_us': 2000, 'last_sample_time_us': 3000, 'duration_ms': 3., 'censored': False}]
        item = payload(xy, np.ones(4, bool), np.array([1., 3., 1., 1.]), events, t)
        self.assertEqual(item['events'][0]['x'], .75)
        self.assertEqual(item['mean_fixation_duration_ms'], 2.)
        with self.assertRaises(ValueError):
            payload(xy, np.array([True, False, True, True]), np.ones(4), events, t)
