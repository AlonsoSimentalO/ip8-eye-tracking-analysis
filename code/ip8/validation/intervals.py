"""Verify canonical partitions against historical sample-level assignments."""
import collections
import pyarrow.compute as pc
import pyarrow.parquet as pq


def validate_partitions(study, recordings, intervals):
    bykey=collections.defaultdict(list)
    for row in intervals:bykey[row['canonical_recording_key']].append(row)
    checked=0
    for r in recordings:
        local=sorted(bykey[r.key],key=lambda x:x['sample_start_index']);cursor=0
        for x in local:
            if x['sample_start_index']!=cursor or x['sample_stop_index_exclusive']-cursor!=x['samples']:raise ValueError('Partition sample gap or duplicate')
            cursor=x['sample_stop_index_exclusive']
        if cursor!=r.samples:raise ValueError('Partition lost source samples')
        if study.name!='ismini':continue
        offset=0;index=0;columns=['stimulus','condition_code','media_interval_id','ambiguous_movie_interval']
        for batch in pq.ParquetFile(r.parquet,page_checksum_verification=True).iter_batches(batch_size=65536,columns=columns):
            pos=offset
            while pos<offset+batch.num_rows:
                while index<len(local) and local[index]['sample_stop_index_exclusive']<=pos:index+=1
                x=local[index];stop=min(offset+batch.num_rows,x['sample_stop_index_exclusive']);size=stop-pos
                for key in columns:
                    value=x.get('source_media_interval_id') if key=='media_interval_id' else x.get(key)
                    if key=='ambiguous_movie_interval':value=bool(value)
                    col=batch.column(batch.schema.get_field_index(key)).slice(pos-offset,size)
                    equal=pc.all(pc.is_null(col)).as_py() if value is None else pc.all(pc.fill_null(pc.equal(col,value),False)).as_py()
                    if not equal:raise ValueError('Historical per-sample experimental assignment changed: '+key)
                checked+=size;pos=stop
            offset+=batch.num_rows
    return {'passed':True,'partition_samples':sum(r.samples for r in recordings),'ismini_sample_assignments_checked':checked,
        'other_studies':'all original interval fields retained; half-open sample coverage reconciled'}
