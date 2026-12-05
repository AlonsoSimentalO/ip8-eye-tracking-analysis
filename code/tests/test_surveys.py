"""Survey contracts: positional losslessness, archive safety and real-source linkage."""
from pathlib import Path
from zipfile import ZipFile
import csv
import io
import json
import tempfile
import unittest
from ip8.surveys.responses import (csv_export, canonical_code, field_dictionary,
                                  participant_column, profile, support_columns, parse_date)
from ip8.surveys.sources import member_path, copy_member, choose_members
from ip8.surveys.linkage import Cohort

ROOT=Path(__file__).resolve().parents[2]


class SurveyContracts(unittest.TestCase):
    def test_repeated_headers_keep_distinct_questions(self):
        h=['Respondent ID']+['']*8+['Participant No','Image','', 'Image']
        sub=['']*10+['a','b','Response']
        fields=field_dictionary('fixture',h,sub)
        self.assertEqual(len({r['field_id'] for r in fields}),13)
        self.assertEqual(fields[10]['question_group'],fields[11]['question_group'])
        self.assertNotEqual(fields[11]['question_group'],fields[12]['question_group'])
        self.assertEqual(fields[11]['source_heading'],'')

    def test_large_respondent_id_and_blank_values_remain_strings(self):
        h=['Respondent ID']+['']*8+['Participant No']
        stream=io.StringIO();w=csv.writer(stream);w.writerows([h,['']*9+['Open-Ended Response'],['9007199254740993']+['']*8+[' Y.01.1.A ']])
        header,sub,rows,enc=csv_export(stream.getvalue().encode())
        self.assertEqual(rows[0][0],'9007199254740993');self.assertEqual(rows[0][9],' Y.01.1.A ')

    def test_malformed_rows_are_rejected(self):
        data=('Respondent ID,'+','.join(['']*9)+'\n'+','.join(['']*10)+'\n1,short\n').encode()
        with self.assertRaises(ValueError):csv_export(data)

    def test_normalization_does_not_guess_malformed_or_cross_project_ids(self):
        self.assertEqual(canonical_code('ismini','Y.01.3.A'),'Y01')
        self.assertEqual(canonical_code('ismini','o5.4'),'O05')
        self.assertIsNone(canonical_code('ismini','YO08.1.A'))
        self.assertIsNone(canonical_code('ismini','some person 01'))
        self.assertEqual(canonical_code('tobias','vs 01'),'VS01')
        self.assertNotEqual(canonical_code('tobias','PS01'),canonical_code('tobias','VS01'))

    def test_dates_are_not_utc_or_submission_selection(self):
        d=parse_date('05/12/2016 01:02:03 PM')
        self.assertEqual((d.month,d.day,d.hour),(5,12,13));self.assertIsNone(d.tzinfo)
        self.assertIsNone(parse_date('not a date'))

    def test_timed_item_groups_are_not_scores(self):
        info=profile('ismini','IL_Mental-Rotation-Test')
        groups=support_columns(info,['']*90,9)
        self.assertTrue(info['timed']);self.assertEqual(len(groups),20)
        self.assertTrue(all(len(g)==4 for g in groups))
        self.assertEqual(profile('ismini','FRS-German')['language'],'DE')
        self.assertEqual(profile('tobias','TC_Q1A_AnC_vS')['activity'],'Q1A_AnC')

    def test_archive_traversal_and_drive_paths_rejected(self):
        for name in ['../bad','/absolute','a/../bad','C:/bad','a\\bad']:
            with self.assertRaises(ValueError):member_path(name)

    def test_source_copy_reuses_identical_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'runs',prefix='survey_unit_') as d:
            root=Path(d);zpath=root/'fixture.zip'
            with ZipFile(zpath,'w') as z:z.writestr('SurveyMonkey/study/form/responses_data/form_condensed.csv',b'original')
            with ZipFile(zpath) as z:
                row={'zip_member':z.namelist()[0],'bytes':8}
                p,h,action=copy_member(z,row,root/'raw');self.assertEqual(p.read_bytes(),b'original')
                self.assertEqual(copy_member(z,row,root/'raw')[2],'verified_existing')
                p.write_bytes(b'changed!')
                with self.assertRaises(ValueError):copy_member(z,row,root/'raw')
                self.assertEqual(p.read_bytes(),b'changed!')

    def test_actual_export_layouts_and_expanded_coverage(self):
        settings=json.loads((ROOT/'configs/studies/surveymonkey.json').read_text())
        count=0;counts={}
        with ZipFile(ROOT/settings['archive']) as z:
            for study,spec in settings['studies'].items():
                for r in choose_members(z,spec['archive_prefixes']):
                    if r['retain'] and r['zip_member'].endswith('.csv'):
                        h,s,body,e=csv_export(z.read(r['zip_member']))
                        pid=participant_column(h);support_columns(profile(study,r['survey_folder']),h,pid)
                        self.assertTrue(all(len(x)==len(h) for x in body));count+=1
                        counts[study]=counts.get(study,0)+len(body)
        self.assertEqual(count,49)
        self.assertEqual(counts,{'ismini':1236,'tobias':407,'rebecca':63})

    def test_real_cohort_and_repeated_recording_context(self):
        settings=json.loads((ROOT/'configs/studies/surveymonkey.json').read_text())
        for name,spec in settings['studies'].items():
            cohort=Cohort(ROOT,name,spec)
            self.assertEqual(sum(p['role']=='primary' for p in cohort.people.values()),spec['expected_primary_people'])
            if name=='tobias':
                info=profile(name,'TC_Q1A_RC_vS');p,key,method=cohort.person('VS13',info)
                links=cohort.recording_links(key,info)
                self.assertEqual(len(links),2);self.assertTrue(all(l['task_context_observed'] for l in links))
                self.assertEqual({l['recording_alias'] for l in links},{'VS-R020','VS-R023'})
                p,key,method=cohort.person('PS01',info)
                self.assertTrue(key.startswith('VS:'));self.assertEqual(p['role'],'auxiliary')
                _,key,_=cohort.person('PS01',profile(name,'TC_pre_PS'));self.assertTrue(key.startswith('PS:'))
            if name=='rebecca':self.assertEqual(len(cohort.legacy),61)


if __name__=='__main__':unittest.main()
