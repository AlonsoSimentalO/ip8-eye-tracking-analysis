"""Representative real-source regressions; full371-record checks are CLI runs."""
from pathlib import Path
import ast
import importlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import pyarrow.parquet as pq
from ip8.studies import Study
from ip8.validation.native import compare_record
from ip8.analysis.quality import summarize_record,compare_historical
from ip8.experiments.intervals import canonical_intervals
from ip8.io.tables import export_rows
from ip8.validation.reference import CORE

ROOT=Path(__file__).resolve().parents[2]


class StudyRegressions(unittest.TestCase):
    def test_actual_tobii_xlsx_optional_cell_coordinates(self):
        study=Study(ROOT,'ismini')
        for source in study.config['references']:
            row=next(export_rows(study.base/source));self.assertTrue(set(CORE).issubset(row));self.assertEqual(len(row),102)

    def test_release_catalog_contracts(self):
        for name in ['ismini','tobias','rebecca']:
            study=Study(ROOT,name);catalog=study.catalog();self.assertEqual(catalog['recordings'],study.config['expected_recordings']);self.assertEqual(catalog['samples'],study.config['expected_samples']);self.assertEqual(catalog['database_valid_recordings'],study.config['expected_valid_recordings'])

    def test_native_bits_and_quality_each_study(self):
        for name in ['ismini','tobias','rebecca']:
            study=Study(ROOT,name);r=study.recordings()[0];self.assertTrue(compare_record(r)['all_core_bits_equal'])
            rows=[summarize_record(r,study.config['gap_markers_us'],chunk=17003)];self.assertTrue(compare_historical(study,rows)[0]['passed'])

    def test_ismini_negative_time_and_invalid_attempt_are_preserved(self):
        study=Study(ROOT,'ismini');records=study.recordings(['IS-R058','IS-R167']);rows=canonical_intervals(study,records)
        self.assertEqual(sum(x['samples'] for x in rows),sum(r.samples for r in records));self.assertTrue(any(x['start_us']<0 for x in rows));self.assertTrue(any(not r.database_valid for r in records))

    def test_intervals_retain_all_source_fields(self):
        for name in ['tobias','rebecca']:
            study=Study(ROOT,name);r=study.recordings()[0];expected=[x for x in study.interval_rows() if study.plugin.interval_identity(x)==r.recording_id];rows=canonical_intervals(study,[r])
            self.assertEqual(len(expected),len(rows))
            for old,new in zip(sorted(expected,key=lambda x:x['start_us']),rows):
                for key,value in old.items():self.assertEqual(value,new[key])

    def test_new_runtime_has_no_historical_script_imports(self):
        for p in (ROOT/'code/ip8').rglob('*.py'):
            tree=ast.parse(p.read_text())
            for node in ast.walk(tree):
                if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute):self.assertFalse(isinstance(node.func.value,ast.Attribute) and ast.unparse(node.func).startswith('sys.path.'))
                if isinstance(node,ast.Import):self.assertFalse(any(x.name.startswith(('validate_phase','rebecca_common','assess_phase')) for x in node.names))
        for module in ['numpy','pyarrow','matplotlib']:
            self.assertTrue(Path(importlib.import_module(module).__file__).resolve().is_relative_to(ROOT/'.venv'))

    def test_cli_is_independent_of_working_directory(self):
        result=subprocess.run([sys.executable,'-B','-m','ip8','--help'],cwd=ROOT/'docs',capture_output=True,text=True)
        self.assertEqual(result.returncode,0);self.assertIn('recover',result.stdout)


if __name__=='__main__':unittest.main()
