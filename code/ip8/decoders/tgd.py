"""Validated raw layout shared by Studio 3.4.6 and 3.4.8, never auto-inferred.

No export masking, pixel projection, clock-origin fitting or scientific filtering.
"""
from pathlib import Path
import re
import struct
import numpy as np

FLOATS = ['gaze_left_x_mm','gaze_left_y_mm','gaze_right_x_mm','gaze_right_y_mm','pupil_left_mm','pupil_right_mm']
NATIVE = np.dtype({'names':['recording_time_us','eye_tracker_timestamp_us',*FLOATS[:4],'opaque','raw_validity_word',*FLOATS[4:]],
    'formats':['<i8','<i8',*['<f4']*4,'V24','<u4','<f4','<f4'], 'offsets':[0,8,16,20,24,28,32,56,60,64], 'itemsize':68})
EVENT = np.dtype([('clock','<i8'),('word','<u4')])
PAIRS = {(0,0),(0,4),(4,0),(4,4),(1,3),(3,1),(2,2)}
VERSIONS = {'3.4.6','3.4.8'}


def read_header(path, size, magic):
    path = Path(path)
    with path.open('rb') as stream: header = stream.read(size)
    if len(header)!=size or header[:8]!=bytes.fromhex(magic): raise ValueError('Unsupported/truncated native header')
    version = re.search(rb'Tobii Studio-(\d+(?:\.\d+)+)', header)
    if not version or version[1].decode() not in VERSIONS: raise ValueError('Software version requires independent validation')
    identifiers = re.findall(rb'[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}', header)
    if path.stem.lower().encode() not in [v.lower() for v in identifiers]: raise ValueError('Native UUID mismatch')
    return header, struct.unpack_from('<Q',header,8)[0], version[1].decode()


class NativeReader:
    def __init__(self, path, expected_version=None):
        self.path = Path(path)
        self.header,self.count,self.version = read_header(self.path,1300,'1220102002000000')
        if expected_version and self.version!=expected_version: raise ValueError('Study/version mismatch')
        if self.path.stat().st_size!=1300+68*self.count: raise ValueError('Native size/count mismatch')

    def batches(self, chunk=65536):
        if chunk<=0: raise ValueError('Chunk size must be positive')
        with self.path.open('rb') as stream:
            stream.seek(1300)
            for start in range(0,self.count,chunk):
                count=min(chunk,self.count-start); block=stream.read(68*count)
                if len(block)!=68*count: raise ValueError('Truncated native payload')
                raw=np.frombuffer(block,dtype=NATIVE); flags=raw['raw_validity_word']; l=(flags>>4)&15; r=flags&15
                if np.any(flags>>8) or not np.isin(flags,[0,4,64,68,19,49,34]).all(): raise ValueError('Unvalidated validity flags')
                yield start,raw

    def companion(self):
        path=self.path.with_suffix('.eventmonitor'); h,n,v=read_header(path,280,'1460108001000000')
        if n!=self.count or v!=self.version or path.stat().st_size!=280+12*n: raise ValueError('Companion version/count/size mismatch')
        return path,h
