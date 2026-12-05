"""Small independent contracts: corruption, missingness, precision and boundaries."""
from pathlib import Path
from dataclasses import replace
from zipfile import ZipFile
import importlib.util
import hashlib
import json
import struct
import tempfile
import unittest
import numpy as np
from ip8.decoders.tgd import NativeReader,NATIVE,EVENT,FLOATS
from ip8.decoders.recovery import recover_record
from ip8.io.tables import export_rows,integer,sqlite_readonly
from ip8.provenance.store import new_run
from ip8.schemas.core import Recording
from ip8.quality.metrics import states,Runs,runs
from ip8.preprocessing.coordinates import project_pixels
from ip8.validation.reference import metric

ROOT=Path(__file__).resolve().parents[2];ROOT.joinpath('runs').mkdir(exist_ok=True)


class Contracts(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=ROOT/'runs',prefix='unit_')
        self.path=Path(self.temp.name).resolve()
        if not self.path.is_relative_to((ROOT/'runs').resolve()):raise RuntimeError('Unsafe temporary cleanup path')
        self.addCleanup(self.temp.cleanup)

    def fixture(self,version='3.4.8',start=10):
        name='aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee';path=self.path/(name+'.tgd');n=7
        raw=np.zeros(n,dtype=NATIVE);raw['recording_time_us']=start+np.arange(n)*16667;raw['eye_tracker_timestamp_us']=1500000000000000+np.arange(n)*16664
        for k in FLOATS:raw[k]=np.arange(n,dtype=np.float32)+1.125
        raw['opaque']=np.frombuffer(bytes(range(24))*n,dtype='V24');raw['raw_validity_word']=[0,4,64,68,19,49,34]
        # Explicit NaN payload and negative zero must survive the writer bit-for-bit.
        raw['gaze_left_x_mm'].view('u4')[3]=0x7fc00021;raw['pupil_right_mm'].view('u4')[3]=0x80000000
        event=np.zeros(n,dtype=EVENT);event['clock']=raw['recording_time_us'];event['word']=[0,1,2,3,4,5,6]
        for p,hsize,magic,data in [(path,1300,'1220102002000000',raw),(path.with_suffix('.eventmonitor'),280,'1460108001000000',event)]:
            h=bytearray(hsize);h[:8]=bytes.fromhex(magic);struct.pack_into('<Q',h,8,n);text=(name+' Tobii Studio-'+version).encode();h[100:100+len(text)]=text;p.write_bytes(bytes(h)+data.tobytes())
        rec=Recording('fixture','RE',name,'FIX-R1','native-person',True,n,path,self.path/'not-used.parquet',version,
            {'display_width_px':1920,'display_height_px':1080,'tracking_width_mm':514.,'tracking_height_mm':290.},{'duration_us':200000})
        return rec

    def test_integer_clocks_never_round_through_float(self):
        self.assertEqual(integer('9007199254740993.0'),9007199254740993)
        with self.assertRaises(ValueError):integer('1.25')

    def test_versions_are_gated(self):
        for v in ['3.4.1','3.4.9','3.4.6.1']:
            with self.assertRaises(ValueError):NativeReader(self.fixture(v).native)

    def test_both_validated_versions_and_all_pairs(self):
        for v in ['3.4.6','3.4.8']:
            r=self.fixture(v);reader=NativeReader(r.native,v);self.assertEqual(sum(len(x) for _,x in reader.batches(3)),7)

    def test_truncated_source_rejected(self):
        r=self.fixture();r.native.write_bytes(r.native.read_bytes()[:-1])
        with self.assertRaises(ValueError):NativeReader(r.native)

    def test_bad_uuid_rejected(self):
        r=self.fixture();p=self.path/'00000000-0000-0000-0000-000000000000.tgd';p.write_bytes(r.native.read_bytes())
        with self.assertRaises(ValueError):NativeReader(p)

    def test_unknown_flags_rejected(self):
        r=self.fixture();data=bytearray(r.native.read_bytes());struct.pack_into('<I',data,1300+56,0x101);r.native.write_bytes(data)
        with self.assertRaises(ValueError):list(NativeReader(r.native).batches())

    def test_raw_roundtrip_nan_payload_and_resume(self):
        r=self.fixture();before=r.native.read_bytes();result=recover_record(r,self.path/'output',chunk=3)
        self.assertTrue(result['full_byte_roundtrip_pass']);mtime=(self.path/'output/FIX-R1.parquet').stat().st_mtime_ns
        self.assertTrue(recover_record(r,self.path/'output')['resumed'])
        self.assertEqual(mtime,(self.path/'output/FIX-R1.parquet').stat().st_mtime_ns);self.assertEqual(before,r.native.read_bytes())

    def test_changed_source_cannot_resume(self):
        r=self.fixture();recover_record(r,self.path/'output');data=bytearray(r.native.read_bytes());data[1300+32]^=1;r.native.write_bytes(data)
        with self.assertRaises(ValueError):recover_record(r,self.path/'output')

    def test_companion_mismatch_is_quarantined(self):
        r=self.fixture();p=r.native.with_suffix('.eventmonitor');data=bytearray(p.read_bytes());struct.pack_into('<q',data,280,999);p.write_bytes(data)
        with self.assertRaises(ValueError):recover_record(r,self.path/'output')
        self.assertTrue((self.path/'output/quarantine/FIX-R1.parquet.partial').exists())
        self.assertFalse((self.path/'output/FIX-R1.parquet').exists())

    def test_preroll_is_a_study_rule_not_a_decoder_filter(self):
        r=self.fixture(start=-931)
        with self.assertRaises(ValueError):recover_record(r,self.path/'strict')
        result=recover_record(replace(r,strict_duration_bounds=False),self.path/'preserved')
        self.assertTrue(result['full_byte_roundtrip_pass']);self.assertEqual(result['samples_outside_db_duration'],1)

    def test_output_cannot_touch_a_study(self):
        with self.assertRaises(ValueError):new_run(ROOT,'fixture','test',ROOT/'Ismini/derived/forbidden')

    def test_run_boundary_continuity(self):
        bad=np.array([False,True,True,True,False,True]);t=np.arange(6)*16667;acc=Runs();acc.update(bad[:2],t[:2]);acc.update(bad[2:4],t[2:4]);acc.update(bad[4:],t[4:]);result=acc.finish(16667)
        self.assertEqual(result['runs'],2);self.assertEqual(result['samples'],4)
        self.assertEqual(result['duration_us_distribution']['max'],float(runs(bad,t,16667).max()*1e6))

    def test_validity_mask_does_not_change_source(self):
        r=self.fixture();raw=np.concatenate([x for _,x in NativeReader(r.native).batches()]);data={k:raw[k].astype(float) for k in FLOATS}
        data.update(validity_left=((raw['raw_validity_word']>>4)&15),validity_right=(raw['raw_validity_word']&15));before=data['gaze_left_x_mm'].copy();masks,_=states(data,r.geometry)
        self.assertEqual(int(masks['any_code0'].sum()),3);np.testing.assert_array_equal(before,data['gaze_left_x_mm'])

    def test_export_rounding_and_missingness_are_separate(self):
        x=metric([1.234,np.nan],[1.23,np.nan],2);self.assertEqual((x['exact'],x['numeric'],x['missingness_matches']),(1,1,2))

    def test_pixel_projection_preserves_frozen_convention(self):
        path=ROOT/'Ismini/reports/tgd_cross_validation/frozen_tgd_poc_reader.py';spec=importlib.util.spec_from_file_location('frozen_pixel_oracle',path);old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
        g=self.fixture().geometry
        for x in [0.,11.125,250.0625,513.99999]:
            row={k:float(x) for k in FLOATS};row.update(validity_left=0,validity_right=4);pred=project_pixels(row,g)
            ref={k:(None if 'right' in k else v) for k,v in row.items()};old.TgdPocReader.project_pixels(ref,g)
            for k in pred:
                if k.endswith('_px'):self.assertEqual(pred[k],ref[k])

    def test_xlsx_relationships_and_shared_strings(self):
        path=self.path/'reference.xlsx'
        with ZipFile(path,'w') as z:
            z.writestr('xl/workbook.xml','<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="Data" sheetId="1" r:id="rId1"/></sheets></workbook>')
            z.writestr('xl/_rels/workbook.xml.rels','<Relationships><Relationship Id="rId1" Target="worksheets/unusual.xml"/></Relationships>')
            z.writestr('xl/sharedStrings.xml','<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><si><t>Clock</t></si></sst>')
            z.writestr('xl/worksheets/unusual.xml','<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row><c r="A1" t="s"><v>0</v></c></row><row><c r="A2"><v>9007199254740993</v></c></row></sheetData></worksheet>')
        self.assertEqual(list(export_rows(path)),[{'Clock':'9007199254740993'}])

    def test_sqlite_is_readonly(self):
        import sqlite3
        path=self.path/'db.sqlite'
        with sqlite3.connect(path) as db:db.execute('CREATE TABLE sample(n INTEGER)')
        with sqlite_readonly(path) as db:
            with self.assertRaises(sqlite3.OperationalError):db.execute('INSERT INTO sample VALUES(1)')


if __name__=='__main__':unittest.main()
