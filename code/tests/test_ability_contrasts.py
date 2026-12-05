"""Support and covariance contracts protect RQ2 from repeated-row and SE errors."""
import unittest
import numpy as np
import pandas as pd
from ip8.models.statistical.ability_contrasts import support, anchor, age_vector
from ip8.models.statistical.association import contrast


class AbilityContrastTests(unittest.TestCase):
    def people(self):
        return pd.DataFrame([{'person_alias': age+str(i), 'age_group': age, 'MRT40': x, 'VSM24': y}
                             for age in ['Younger', 'Older'] for i, (x, y) in enumerate([(0, 0), (2, 0), (0, 2)])])

    def test_hull_rejects_bounding_box_extrapolation(self):
        rows = support([[.5, .5], [2, 2]], self.people(), 3, 3)
        self.assertTrue(rows[0]['supported'])
        self.assertFalse(rows[1]['supported'])
        self.assertEqual(rows[1]['Older_people'], 3)

    def test_repeated_episodes_are_not_support_people(self):
        p = self.people()
        with self.assertRaises(ValueError): support([[0, 0]], pd.concat([p, p]), 2)

    def test_contrast_uses_cross_covariance(self):
        fit = {'beta': np.array([2., 3.]), 'cov': np.array([[4., -1.], [-1., 9.]]), 'critical': 1.96, 'method': 'test'}
        row = contrast(fit, np.array([1., 2.]), 'age')
        self.assertEqual(row['estimate'], 8.)
        self.assertAlmostEqual(row['standard_error'], 6.)
        scaling = {'MRT40': {'mean': 10., 'sample_sd': 2.}, 'VSM24': {'mean': 5., 'sample_sd': 1.}}
        np.testing.assert_array_equal(age_vector(['Older', 'Older_x_MRT'], 'M4_age_MRT', 14, 5, scaling), [1, 2])

    def test_anchor_remains_an_actual_profile(self):
        scaling = {f: {'sample_sd': 1} for f in ['MRT40', 'VSM24']}
        np.testing.assert_array_equal(anchor([[0, 0], [1, 1], [10, 10]], scaling), [1, 1])
        self.assertIsNone(anchor([], scaling))
