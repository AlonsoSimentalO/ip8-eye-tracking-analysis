from dataclasses import dataclass, field
from pathlib import Path
import pyarrow as pa
from ip8.decoders.tgd import FLOATS

RAW_COLUMNS = ['sample_index','recording_time_us','eye_tracker_timestamp_us',*FLOATS,'raw_validity_word','validity_left','validity_right']


@dataclass
class Recording:
    study: str
    project: str
    recording_id: str
    alias: str
    participant_id: str
    database_valid: bool
    samples: int
    native: Path
    parquet: Path
    version: str
    geometry: dict
    metadata: dict = field(repr=False)
    strict_duration_bounds: bool = True

    @property
    def key(self): return f'{self.study}:{self.project}:{self.recording_id}'

    @property
    def duration_us(self):
        return self.metadata.get('duration_us', self.metadata.get('db_stop',0)-self.metadata.get('db_start',0))


def recovered_schema():
    return pa.schema([pa.field('study',pa.string(),False),pa.field('recording_key',pa.string(),False),
        pa.field('native_participant_id',pa.string(),False),pa.field('database_valid',pa.bool_(),False),
        pa.field('sample_index',pa.uint64(),False),pa.field('recording_time_us',pa.int64(),False),pa.field('eye_tracker_timestamp_us',pa.int64(),False),
        *[pa.field(k,pa.float32(),False) for k in FLOATS],pa.field('raw_validity_word',pa.uint32(),False),
        pa.field('validity_left',pa.uint8(),False),pa.field('validity_right',pa.uint8(),False),
        pa.field('native_unmapped_bytes_32_55',pa.binary(24),False),pa.field('eventmonitor_word',pa.uint32(),False)])
