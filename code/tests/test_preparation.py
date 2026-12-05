"""Strict import and support contracts: no rescore or eligibility assumptions."""
from pathlib import Path
import tempfile
import unittest
import pyarrow.parquet as pq
from ip8.analysis.preparation import supplied_table, supplied_number, source_identity, range_overlap, write_table


class PreparationContracts(unittest.TestCase):
    def test_unheaded_row_index_does_not_shift_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'scores.txt'
            path.write_text('Participants\tMRT40\tVSM24\n1\ty01.01.A\t40\t-4\n2\to01.06.A\t8\t20\n', encoding='utf-8')
            rows, extra = supplied_table(path)
            self.assertTrue(extra)
            self.assertEqual([(r['candidate_code'], r['MRT40'], r['VSM24']) for r in rows], [('Y01', '40', '-4'), ('O01', '8', '20')])
            self.assertEqual(rows[0]['source_csv_record_ordinal'], 2)
            self.assertEqual(rows[0]['_source_row_index'], '1')

    def test_duplicates_or_unexplained_extra_cells_stop_import(self):
        for text in ['Participants\tMRT40\nY01.01.A\t10\nY01.02.B\t20\n',
                     'Participants\tMRT40\nnot-an-index\tY01.01.A\t10\n',
                     'Participants\tMRT40\nY01.01.A\t10\textra\nO01.01.A\t20\n']:
            with self.subTest(text=text), tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp)/'scores.txt'; p.write_text(text, encoding='utf-8')
                with self.assertRaises(ValueError): supplied_table(p)

    def test_unknown_identity_is_not_fuzzily_repaired(self):
        self.assertEqual(source_identity('o8.03.A'), ('O08', 3, 'A'))
        for value in ['YO08.03.A', 'Y01.99.A', 'O01', 'Y01.01.C']:
            with self.assertRaises(ValueError): source_identity(value)

    def test_supplied_negative_VSM_is_not_clipped_or_imputed(self):
        self.assertEqual(supplied_number('-4', -24, 24), -4)
        self.assertEqual(supplied_number('0', 0, 40), 0)
        for text in ['NaN', 'Infinity', '', '41']:
            with self.assertRaises((ValueError, ArithmeticError)): supplied_number(text, 0, 40)

    def test_common_range_counts_are_not_a_density_or_matching_claim(self):
        r = range_overlap({'Younger': [8, 20, 40], 'Older': [4, 8, 12]})
        self.assertEqual((r['lower'], r['upper']), (8, 12))
        self.assertEqual(r['counts_in_common_range'], {'Younger': 1, 'Older': 2})
        self.assertFalse(range_overlap({'Younger': [20], 'Older': [4]})['nonempty'])

    def test_missing_episode_quality_remains_null_in_typed_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'source.view'
            write_table(path, [{'candidate_code': 'O08', 'captured': False, 'availability_percent': None},
                               {'candidate_code': 'Y01', 'captured': True, 'availability_percent': 0.0}])
            rows = pq.read_table(str(path)+'.parquet').to_pylist()
            self.assertIsNone(rows[0]['availability_percent'])
            self.assertEqual(rows[1]['availability_percent'], 0)
            self.assertTrue(Path(str(path)+'.csv').exists())


if __name__ == '__main__': unittest.main()
