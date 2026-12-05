"""Bounded independent native-versus-Parquet checks for every historical release."""
import hashlib
import numpy as np
import pyarrow.parquet as pq
from ip8.decoders.tgd import NativeReader, NATIVE, EVENT, FLOATS
from ip8.provenance.store import sha256


def compare_record(record, chunk=65536):
    reader=NativeReader(record.native,record.version); event_path,event_header=reader.companion()
    pf=pq.ParquetFile(record.parquet,page_checksum_verification=True)
    if pf.metadata.num_rows!=record.samples or reader.count!=record.samples: raise ValueError('Manifest/native/Parquet count mismatch')
    columns=['sample_index','recording_time_us','eye_tracker_timestamp_us',*FLOATS,'raw_validity_word','validity_left','validity_right']
    linkage={k:v for k,v in [('recording_id',record.recording_id),('participant_id',record.participant_id),('database_valid',record.database_valid)] if k in pf.schema_arrow.names}
    columns+=list(linkage)
    proof='native_unmapped_bytes_32_55' in pf.schema_arrow.names
    if proof: columns+=['native_unmapped_bytes_32_55','eventmonitor_word']
    # Existing content hashes are authoritative; never rewrite an expected hash.
    if sha256(record.parquet)!=record.metadata['output_sha256']: raise ValueError('Historical Parquet content changed')
    h=hashlib.sha256(reader.header); eh=hashlib.sha256(event_header); cursor=0; previous=None
    batches=iter(pf.iter_batches(batch_size=chunk,columns=columns))
    with event_path.open('rb') as stream:
        stream.seek(280)
        for start,raw in reader.batches(chunk):
            batch=next(batches); n=len(raw)
            if batch.num_rows!=n or any(c.null_count for c in batch.columns): raise ValueError('Parquet null/count regression')
            for key,expected in linkage.items():
                if batch.column(batch.schema.get_field_index(key)).unique().to_pylist()!=[expected]:raise ValueError('Historical linkage regression')
            values={k:batch.column(batch.schema.get_field_index(k)).to_numpy(zero_copy_only=False) for k in columns if k!='native_unmapped_bytes_32_55'}
            if not np.array_equal(values['sample_index'],np.arange(start,start+n,dtype=np.uint64)): raise ValueError('Sample index regression')
            for key in ['recording_time_us','eye_tracker_timestamp_us',*FLOATS,'raw_validity_word']:
                equal=np.array_equal(values[key].view('<u4'),raw[key].view('<u4')) if key in FLOATS else np.array_equal(values[key],raw[key])
                if not equal: raise ValueError('Native value/bit regression: '+key)
            flags=raw['raw_validity_word']
            if not np.array_equal(values['validity_left'],(flags>>4)&15) or not np.array_equal(values['validity_right'],flags&15): raise ValueError('Validity regression')
            ev=np.frombuffer(stream.read(12*n),dtype=EVENT)
            if len(ev)!=n or not np.array_equal(ev['clock'],raw['recording_time_us']): raise ValueError('Companion clock regression')
            for k in ['recording_time_us','eye_tracker_timestamp_us']:
                clock=raw[k]
                if np.any(np.diff(clock)<=0) or (previous is not None and clock[0]<=previous[k]): raise ValueError('Nonmonotonic clocks')
            previous={k:int(raw[k][-1]) for k in ['recording_time_us','eye_tracker_timestamp_us']}
            if proof:
                rebuilt=np.empty(n,dtype=NATIVE)
                for k in ['recording_time_us','eye_tracker_timestamp_us',*FLOATS,'raw_validity_word']: rebuilt[k]=values[k]
                col=batch.column(batch.schema.get_field_index('native_unmapped_bytes_32_55'))
                rebuilt['opaque']=np.frombuffer(col.buffers()[1],dtype='V24',count=n,offset=col.offset*24)
                rebuilt_event=np.empty(n,dtype=EVENT); rebuilt_event['clock']=values['recording_time_us']; rebuilt_event['word']=values['eventmonitor_word']
                h.update(rebuilt.tobytes());eh.update(rebuilt_event.tobytes())
            cursor+=n
    if next(batches,None) is not None or cursor!=record.samples: raise ValueError('Unconsumed samples')
    if proof and (h.hexdigest()!=sha256(record.native) or eh.hexdigest()!=sha256(event_path)): raise ValueError('Full native-byte reconstruction regression')
    return {'study':record.study,'recording':record.alias,'recording_key':record.key,'samples':cursor,'database_valid':record.database_valid,
        'all_core_bits_equal':True,'historical_output_hash_match':True,'companion_clock_match':True,'full_byte_proof':proof,
        'proof_scope':'entire native+companion bytes' if proof else 'all exported native numerical fields; legacy Ismini did not store opaque bytes'}
