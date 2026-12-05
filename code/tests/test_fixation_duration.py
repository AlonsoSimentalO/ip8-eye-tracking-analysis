"""Test endpoint arithmetic and gate behavior independently of source outcomes."""
import unittest
import numpy as np
from ip8.validation.fixation_duration import duration_summary, aggregate_comparison, aggregate_gate, candidate_events
from ip8.features.fixation import event_bins, detect
from ip8.analysis.fixation_phase5 import eligibility


class FixationDurationTests(unittest.TestCase):
    def test_one_event_one_contribution(self):
        self.assertEqual(duration_summary([{'duration_ms': 100}, {'duration_ms': 300}])['mean_ms'], 200)
        self.assertIsNone(duration_summary([])['mean_ms'])
        with self.assertRaises(ValueError):
            duration_summary([{'duration_ms': np.nan}])

    def test_mean_and_count_are_distinct(self):
        a = aggregate_comparison([{'duration_ms': 200}], [{'duration_ms': 100}, {'duration_ms': 300}])
        self.assertEqual(a['error_ms'], 0)
        self.assertEqual(a['candidate_reference_count_ratio'], .5)

    def test_gate_does_not_hide_a_bad_segment(self):
        targets = {'median_absolute_error_ms': 20, 'maximum_absolute_error_ms': 40,
                   'median_absolute_relative_error_percent': 10, 'maximum_absolute_relative_error_percent': 20}
        rows = [{'absolute_error_ms': 1, 'absolute_relative_error_percent': 1}]*9
        rows += [{'absolute_error_ms': 100, 'absolute_relative_error_percent': 50}]
        self.assertFalse(aggregate_gate(rows, targets)['pass'])
        self.assertFalse(aggregate_gate([], targets)['pass'])

    def test_eye_switch_splits_cached_event(self):
        t = np.arange(100)*3333
        mask = np.ones(100, bool)
        state = np.r_[np.ones(50), np.ones(50)*2]
        events = candidate_events(np.ones(100, dtype=int), t, mask, state)
        self.assertEqual(len(events), 2)
        self.assertAlmostEqual(events[0]['duration_ms'], 49*3.333)
        self.assertTrue(events[0]['censored'])

    def test_midpoint_assignment_counts_each_complete_event_once(self):
        events = [{'start_time_us': 0, 'last_sample_time_us': 100000, 'duration_ms': 100, 'censored': False},
                  {'start_time_us': 400000, 'last_sample_time_us': 600000, 'duration_ms': 200, 'censored': False},
                  {'start_time_us': 900000, 'last_sample_time_us': 999000, 'duration_ms': 99, 'censored': True}]
        bins = event_bins(events, 0, 1000000)
        self.assertEqual(sum(b['complete_events'] for b in bins), 2)
        self.assertEqual(bins[5]['mean_event_duration_ms'], 200)
        self.assertIsNone(bins[9]['mean_event_duration_ms'])

    def test_eligibility_does_not_replace_historical_support(self):
        generation = {'complete_fixation_events': 100, 'mean_fixation_duration_ms': 200}
        self.assertFalse(eligibility({'eligible': False}, generation, 2)[0])
        self.assertTrue(eligibility({'eligible': True}, generation, 2)[0])
        self.assertFalse(eligibility({'eligible': True}, {**generation, 'complete_fixation_events': 1}, 2)[0])

    def test_raw_retains_invalid_finite_channels(self):
        n = 300
        data = {'recording_time_us': np.arange(n)*3333,
                'gaze_left_x_mm': np.full(n, 500.), 'gaze_right_x_mm': np.full(n, 500.),
                'gaze_left_y_mm': np.full(n, 300.), 'gaze_right_y_mm': np.full(n, 300.),
                'validity_left': np.full(n, 4), 'validity_right': np.full(n, 4),
                'candidate_eye_positions': np.tile([500., 300., 2400., 500., 300., 2400.], (n, 1))}
        geometry = {'tracking_width_mm': 2406., 'tracking_height_mm': 1345.}
        detector = {'name': 'fixed', 'kind': 'ivt', 'threshold': 30, 'window_us': 20000, 'min_fix_ms': 60, 'merge': True}
        _, _, raw = detect(data, geometry, detector, 'Raw')
        _, _, strict = detect(data, geometry, detector, 'Strict')
        self.assertEqual(raw['detector_input_rows'], n)
        self.assertEqual(strict['detector_input_rows'], 0)
        self.assertTrue(raw['all_rows_retained_at_generation'])
