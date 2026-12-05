"""Protect annotation-state and exact-clock distinctions in read-only AOI audits."""
import csv
from pathlib import Path
import tempfile
import unittest
import numpy as np
from ip8.analysis.aoi_feasibility import export_inventory
from ip8.io.studio_aoi import read_studio_aois, timestamp_us


class AOISourceContracts(unittest.TestCase):
    def inspect(self, first, second, second_clock=200):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'reference.csv'
            base = {'RecordingTimestamp': '0', 'ParticipantName': 'private', 'RecordingName': 'private',
                'StudioTestName': 'test', 'MediaName': 'P1M.avi', 'FixationFilter': 'I-VT filter',
                'GazeEventType': 'Fixation', 'MediaPosX (ADCSpx)': '-320', 'MediaPosY (ADCSpx)': '-180',
                'MediaWidth': '1920', 'MediaHeight': '1080', 'RecordingResolution': '1280 x 720'}
            rows = [{**base, 'EyeTrackerTimestamp': str(clock), 'GazePointIndex': str(i),
                     'AOI[A]Hit': a, 'AOI[B]Hit': b}
                    for i, (clock, (a, b)) in enumerate(zip([100, second_clock], [first, second]), 1)]
            with path.open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
            return export_inventory(path, {'r': ({'recording_alias': 'R001', 'candidate_person': 'C001'},
                np.array([100, 200], dtype=np.int64))}, {('private', 'private', 'test'): 'r'})

    def test_blank_inactive_miss_and_overlap_are_distinct(self):
        result, rows = self.inspect(('1', '1'), ('-1', '0'))
        self.assertEqual(result['simultaneous_positive_hit_columns'], {'0': 1, '2': 1})
        self.assertEqual(rows[0]['inactive_minus1'], 1)
        self.assertEqual(rows[1]['active_no_hit0'], 1)
        blank_result, blank_rows = self.inspect(('', ''), ('', ''))
        self.assertTrue(all(r['blank'] == 2 and r['active_no_hit0'] == 0 for r in blank_rows))
        self.assertEqual(blank_result['positive_hits_by_event_type'], {})
        self.assertNotIn('private', repr(result)+repr(rows))

    def test_unmatched_clock_cannot_be_silently_relinked(self):
        with self.assertRaisesRegex(ValueError, 'previously exact-aligned'):
            self.inspect(('1', '0'), ('0', '1'), second_clock=201)

    def test_unknown_annotation_code_is_not_a_miss(self):
        with self.assertRaisesRegex(ValueError, 'Unrecognized'):
            self.inspect(('2', '0'), ('0', '1'))


class AOIDefinitionContracts(unittest.TestCase):
    def parse(self, text):
        with tempfile.TemporaryDirectory() as temporary:
            p = Path(temporary)/'source.txt'; p.write_text(text, encoding='utf-8')
            return read_studio_aois(p)

    SOURCE = ('AOI name: Building\nNumber of Keyframes: 2\nNumber of Vertices: 3\n'
              'Keyframe timestamp = 00:00:00.000\nActive: False\nX\tY\n0,25\t1,5\n2\t1\n1\t3\n'
              'Keyframe timestamp = 00:00:01.001\nActive: True\nX\tY\n0,5\t1,5\n2\t1\n1\t3\n')

    def test_decimal_comma_and_exact_clock_keep_activation(self):
        obj = self.parse(self.SOURCE)[0]
        self.assertEqual(obj['keyframes'][0]['vertices'][0], [.25, 1.5])
        self.assertFalse(obj['keyframes'][0]['active'])
        self.assertEqual(obj['keyframes'][1]['time_us'], 1001000)
        self.assertEqual(timestamp_us('01:02:03.004'), 3723004000)

    def test_corrupt_counts_or_duplicate_times_cannot_be_repaired_silently(self):
        for text in [self.SOURCE.replace('Keyframes: 2', 'Keyframes: 3'),
                     self.SOURCE.replace('Vertices: 3', 'Vertices: 4'),
                     self.SOURCE.replace('00:00:01.001', '00:00:00.000')]:
            with self.assertRaises(ValueError): self.parse(text)

    def test_missing_activation_or_nonfinite_geometry_is_rejected(self):
        for text in [self.SOURCE.replace('Active: False\n', ''), self.SOURCE.replace('0,25', 'NaN')]:
            with self.assertRaises(ValueError): self.parse(text)
