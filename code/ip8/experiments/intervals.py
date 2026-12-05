import collections
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from ip8.io.tables import read_csv
from ip8.provenance.store import sha256


def canonical_intervals(study, recordings):
    """Consume verified sidecars, not rerun exploratory raw metadata hypotheses.

    Source scene IDs and mappings remain in the historical sidecars. Ismini's
    common view partitions movie envelopes and gaps, not invented questionnaire
    exposure. Rich legacy page-span evidence is linked, not relabelled as movies.
    """
    source=study.base/study.config['intervals'];allrows=study.interval_rows();byid=collections.defaultdict(list)
    for row in allrows:byid[study.plugin.interval_identity(row)].append(row)
    result=[];source_hash=sha256(source)
    for record in recordings:
        local=byid[record.recording_id]
        if study.name!='ismini':
            cursor=0;time_cursor=0
            for x in sorted(local,key=lambda x:x['start_us']):
                if x['sample_start_index']!=cursor or x['start_us']!=time_cursor:raise ValueError('Historical partition gap/overlap')
                result.append({**x,'study':study.name,'canonical_recording_key':record.key,'source_interval_sha256':source_hash})
                cursor=x['sample_stop_index_exclusive'];time_cursor=x['stop_us']
            if cursor!=record.samples:raise ValueError('Incomplete historical partition')
        else:
            t=pq.ParquetFile(record.parquet).read(columns=['recording_time_us'])['recording_time_us'].combine_chunks().to_numpy()
            duration=max(int(record.metadata['db_stop']-record.metadata['db_start']),int(t[-1])+1)
            beginning=min(0,int(t[0]));bounds={beginning,duration}
            for x in local:bounds.update([max(beginning,min(duration,x['start_us'])),max(beginning,min(duration,x['stop_us']))])
            boundaries=sorted(bounds);cursor=0
            for i,(start,stop) in enumerate(zip(boundaries,boundaries[1:]),1):
                matches=[x for x in local if x['start_us']<=start and x['stop_us']>=stop];x=matches[0] if len(matches)==1 else None
                lo=int(np.searchsorted(t,start));hi=int(np.searchsorted(t,stop))
                if lo!=cursor:raise ValueError('Canonical partition gap');
                result.append({'study':study.name,'canonical_recording_key':record.key,'recording_alias':record.alias,'segment_id':record.alias+f'-I{i:03d}',
                    'activity_kind':'movie' if x else 'ambiguous_movie' if matches else 'unassigned_capture',
                    'condition_code':x['condition_code'] if x else None,'stimulus':x['stimulus'] if x else None,
                    'source_media_interval_id':x['media_interval_id'] if x else None,'ambiguous_movie_interval':len(matches)>1,
                    'start_us':start,'stop_us':stop,'sample_start_index':lo,'sample_stop_index_exclusive':hi,'samples':hi-lo,
                    'mapping_evidence':'exact verified media envelopes; unmatched capture is explicit', 'source_interval_sha256':source_hash})
                cursor=hi
            if cursor!=record.samples:raise ValueError('Canonical sample coverage failed')
    if sum(x['samples'] for x in result)!=sum(r.samples for r in recordings):raise ValueError('Global partition count mismatch')
    return result


def write_intervals(path, rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    pq.write_table(pa.Table.from_pylist([{k:r.get(k) for k in keys} for r in rows]),path,compression='zstd',write_page_checksum=True)


def metadata_sources(study):
    """Published identity/behaviour tables remain addressable without PII copying."""
    relative={'ismini':['reports/participant_coverage/audit.json','reports/experimental_reconstruction/recording_linkage.csv','reports/experimental_reconstruction/questionnaire_page_spans.csv'],
        'tobias':['derived/experimental_structure/v1/participant_coverage.csv','derived/experimental_structure/v1/candidate_code_coverage.csv'],
        'rebecca':['derived/experimental_structure/v1/participants.csv','derived/experimental_structure/v1/behavioural_trials.parquet','derived/experimental_structure/v1/questionnaire_versions.csv','derived/experimental_structure/v1/vsm_responses.csv']}
    return [{'path':(study.base/p).relative_to(study.root).as_posix(),'sha256':sha256(study.base/p)} for p in relative[study.name]]
