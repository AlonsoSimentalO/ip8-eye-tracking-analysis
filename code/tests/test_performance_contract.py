"""Scientific contracts specific to supplied route-recall linkage and contrasts."""
import unittest
import numpy as np
import pandas as pd
from ip8.models.statistical.performance import (
    recall_score, score_support, observed_positions, performance_design, age_at_score)
from ip8.models.statistical.association import contrast


class PerformanceContractTests(unittest.TestCase):
    def test_integer_score_contract(self):
        for text, expected in [('0', 0), ('7.0', 7), ('3', 3)]:
            self.assertEqual(recall_score(text), expected)
        for text in ['', 'nan', 'Infinity', '-1', '7.1', '3.5', '8']:
            with self.assertRaises(ValueError): recall_score(text)

    def test_support_requires_unique_people_and_exact_context(self):
        rows = [{'person_alias': str(i), 'stimulus': 'P1A', 'turn_recall': 4,
                 'age_group': 'Younger' if i < 3 else 'Older'} for i in range(6)]
        rows += [{'person_alias': '9', 'stimulus': 'P2A', 'turn_recall': 4, 'age_group': 'Older'}]
        result = score_support(pd.DataFrame(rows), ['P1A', 'P2A'])
        self.assertTrue(result[4]['supported']); self.assertFalse(result[12]['supported'])
        with self.assertRaises(ValueError): score_support(pd.DataFrame(rows+[rows[0]]), ['P1A'])

    def test_observed_positions_precede_quality_selection(self):
        r = pd.DataFrame([{'person_alias': 'p', 'phase': 'Part1', 'stimulus': s,
            'recording_id': 'r', 'start_us': t, 'eligible': ok}
            for s, t, ok in [('P1A', 20, True), ('P2M', 10, False), ('P1R', 30, True)]])
        ordered = observed_positions(r)
        self.assertEqual(ordered.loc[ordered.eligible, 'observed_block_position'].tolist(), [2, 3])
        with self.assertRaises(ValueError): observed_positions(r[r.eligible])

    def test_interaction_contrast_uses_full_covariance(self):
        names = ['Intercept', 'Older', 'Recall_center4', 'Older_x_Recall']
        cov = np.eye(4); cov[1, 3] = cov[3, 1] = .4
        v = age_at_score(names, 6)
        fit = {'beta': np.array([0, .1, .2, .3]), 'cov': cov, 'critical': 1.96, 'method': 'test'}
        result = contrast(fit, v, 'test')
        self.assertAlmostEqual(result['estimate'], .7)
        self.assertAlmostEqual(result['standard_error'], np.sqrt(1+4+1.6))

    def test_subset_design_drops_only_absent_stimulus_columns(self):
        rows = [{'age_group': 'Younger', 'turn_recall': s, 'stimulus': stimulus, 'phase': 'Part1',
            'observed_block_position': 1, 'Support_between_10pp': 0, 'Support_within_10pp': 0}
            for stimulus, s in [('P1A', 3), ('P2A', 4)]]
        x, names = performance_design(rows, 'S_abstract', {'stimuli': ['P1A', 'P2A', 'P1R'], 'score_center': 4})
        self.assertIn('Stimulus_P2A', names); self.assertNotIn('Stimulus_P1R', names)
        self.assertEqual(x.shape[1], len(names)); self.assertTrue(np.isfinite(x).all())
