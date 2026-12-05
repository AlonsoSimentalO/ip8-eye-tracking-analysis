"""One shared lossless writer, with explicit inputs, output location and resume proof."""
from pathlib import Path
import hashlib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from ip8.decoders.tgd import NativeReader,NATIVE,EVENT,FLOATS
from ip8.schemas.core import recovered_schema
from ip8.io.tables import write_json,load_json
from ip8.provenance.store import fingerprint,sha256,code_digest


def verify_recovered(path, headers, native_sha, event_sha, count, record=None):
    pf=pq.ParquetFile(path,page_checksum_verification=True)
    if not pf.schema_arrow.remove_metadata().equals(recovered_schema()) or pf.metadata.num_rows!=count: raise ValueError('Recovered schema/count mismatch')
    th=hashlib.sha256(headers[0]); eh=hashlib.sha256(headers[1]);cursor=0
    for batch in pf.iter_batches(batch_size=65536):
        n=batch.num_rows; values={k:batch.column(batch.schema.get_field_index(k)) for k in batch.schema.names}
        if any(v.null_count for v in values.values()): raise ValueError('Raw columns must not be masked/null')
        if record is not None:
            for key,expected in [('study',record.study),('recording_key',record.key),('native_participant_id',record.participant_id),('database_valid',record.database_valid)]:
                if values[key].unique().to_pylist()!=[expected]:raise ValueError('Recovered recording/participant linkage mismatch')
        raw=np.empty(n,dtype=NATIVE)
        for key in ['recording_time_us','eye_tracker_timestamp_us',*FLOATS,'raw_validity_word']: raw[key]=values[key].to_numpy()
        opaque=values['native_unmapped_bytes_32_55']; raw['opaque']=np.frombuffer(opaque.buffers()[1],dtype='V24',count=n,offset=opaque.offset*24)
        flags=raw['raw_validity_word']
        if not np.array_equal(values['validity_left'].to_numpy(),(flags>>4)&15) or not np.array_equal(values['validity_right'].to_numpy(),flags&15): raise ValueError('Recovered validity mismatch')
        if not np.array_equal(values['sample_index'].to_numpy(),np.arange(cursor,cursor+n,dtype=np.uint64)): raise ValueError('Recovered index mismatch')
        ev=np.empty(n,dtype=EVENT);ev['clock']=raw['recording_time_us'];ev['word']=values['eventmonitor_word'].to_numpy()
        th.update(raw.tobytes());eh.update(ev.tobytes());cursor+=n
    if cursor!=count or th.hexdigest()!=native_sha or eh.hexdigest()!=event_sha: raise ValueError('Full byte roundtrip failed')
    return {'samples':cursor,'full_byte_roundtrip_pass':True}


def recover_record(record, directory, chunk=65536):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    target=directory/(record.alias+'.parquet'); receipt=directory/(record.alias+'.json')
    reader=NativeReader(record.native,record.version);event_path,event_header=reader.companion()
    if reader.count!=record.samples or not reader.count: raise ValueError('Unsupported sample count')
    before=[fingerprint(p) for p in [record.native,event_path]];digest=code_digest()
    if receipt.exists():
        old=load_json(receipt)
        if old['source']!=before or old['package_sha256']!=digest or old['recording_key']!=record.key or sha256(target)!=old['output_sha256']: raise ValueError('Resume requires identical sources,code and output')
        verify_recovered(target,[reader.header,event_header],before[0]['sha256'],before[1]['sha256'],reader.count,record)
        return {**old,'resumed':True}
    if target.exists(): raise ValueError('Unmanifested output exists; quarantine/investigate before recovery')
    temporary=target.with_suffix('.parquet.partial');schema=recovered_schema();previous=None;outside=0
    try:
        with event_path.open('rb') as event_stream,pq.ParquetWriter(temporary,schema.with_metadata({b'format':b'ip8-native-core-v1',b'package_sha256':digest.encode(),b'policy':b'raw unmasked float32/int64; original opaque bytes retained'}),compression='zstd',write_page_checksum=True,data_page_version='2.0') as writer:
            event_stream.seek(280)
            for start,raw in reader.batches(chunk):
                n=len(raw);event=np.frombuffer(event_stream.read(12*n),dtype=EVENT)
                if len(event)!=n or not np.array_equal(event['clock'],raw['recording_time_us']): raise ValueError('Companion clock mismatch')
                for key in ['recording_time_us','eye_tracker_timestamp_us']:
                    a=raw[key]
                    if np.any(np.diff(a)<=0) or (previous is not None and a[0]<=previous[key]): raise ValueError('Nonmonotonic clocks')
                beyond=(raw['recording_time_us']<0)|(raw['recording_time_us']>record.duration_us);outside+=int(beyond.sum())
                if record.strict_duration_bounds and beyond.any():raise ValueError('Sample outside study-specific recording bounds')
                previous={k:int(raw[k][-1]) for k in ['recording_time_us','eye_tracker_timestamp_us']}
                columns={'study':pa.array([record.study]*n),'recording_key':pa.array([record.key]*n),'native_participant_id':pa.array([record.participant_id]*n),
                    'database_valid':pa.array([record.database_valid]*n),'sample_index':pa.array(np.arange(start,start+n,dtype=np.uint64))}
                columns.update({k:pa.array(raw[k]) for k in ['recording_time_us','eye_tracker_timestamp_us',*FLOATS,'raw_validity_word']})
                columns['validity_left']=pa.array(((raw['raw_validity_word']>>4)&15).astype(np.uint8));columns['validity_right']=pa.array((raw['raw_validity_word']&15).astype(np.uint8))
                columns['native_unmapped_bytes_32_55']=pa.FixedSizeBinaryArray.from_buffers(pa.binary(24),n,[None,pa.py_buffer(raw['opaque'].tobytes())]);columns['eventmonitor_word']=pa.array(event['word'])
                writer.write_table(pa.Table.from_arrays([columns[k] for k in schema.names],schema=schema),row_group_size=chunk)
        result=verify_recovered(temporary,[reader.header,event_header],before[0]['sha256'],before[1]['sha256'],reader.count,record)
        if before!=[fingerprint(p) for p in [record.native,event_path]]: raise ValueError('Source changed during conversion')
        temporary.replace(target)
        for suffix,header in [('tgd',reader.header),('eventmonitor',event_header)]: (directory/(record.alias+'.'+suffix+'.header.bin')).write_bytes(header)
        result.update(recording_key=record.key,source=before,package_sha256=digest,output_sha256=sha256(target),output=target.name,resumed=False,
            samples_outside_db_duration=outside,strict_duration_bounds=record.strict_duration_bounds)
        write_json(receipt,result);return result
    except Exception:
        if temporary.exists():
            quarantine=directory/'quarantine';quarantine.mkdir(exist_ok=True);temporary.replace(quarantine/temporary.name)
        raise
