"""Bounded Parquet episode access using exact historical half-open intervals."""
import collections
import numpy as np
import pyarrow.parquet as pq


def learning_arrays(study, episodes, on_source=None, extra_columns=()):
    groups=collections.defaultdict(list)
    for row in episodes:groups[row['recording_id']].append(row)
    records={r.recording_id:r for r in study.recordings()}
    columns=['recording_time_us','gaze_left_x_mm','gaze_left_y_mm','gaze_right_x_mm','gaze_right_y_mm','validity_left','validity_right',*extra_columns]
    for rid,local in groups.items():
        record=records[rid]
        if on_source:on_source(record.parquet)
        pf=pq.ParquetFile(record.parquet);chunks={r['media_interval_id']:[] for r in local}
        for i in range(pf.num_row_groups):
            stats=pf.metadata.row_group(i).column(pf.schema_arrow.get_field_index('recording_time_us')).statistics
            if stats and stats.has_min_max and not any(stats.max>=r['start_us'] and stats.min<r['stop_us'] for r in local):continue
            table=pf.read_row_group(i,columns=columns);data={k:table[k].to_numpy() for k in columns};t=data['recording_time_us']
            for row in local:
                mask=(t>=row['start_us'])&(t<row['stop_us'])
                if mask.any():chunks[row['media_interval_id']].append({k:v[mask] for k,v in data.items()})
        for row in local:
            data={k:np.concatenate([c[k] for c in chunks[row['media_interval_id']]]) for k in columns}
            if len(data['recording_time_us'])!=row['samples']:raise ValueError('Episode/source count mismatch')
            yield row,record,data
