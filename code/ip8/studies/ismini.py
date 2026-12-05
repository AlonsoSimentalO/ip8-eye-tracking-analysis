from ip8.schemas.core import Recording
from .release import native_path


def record(study, row, index):
    geometry={k:row[k] for k in ['display_width_px','display_height_px','tracking_width_mm','tracking_height_mm']}
    return Recording(study.name,'IS',row['recording_id'],f'IS-R{index:03d}',row['participant_id'],row['database_valid'],row['samples_written'],
        study.base/native_path(row['source']),study.core/native_path(row['output']),row['recording_version'],geometry,row,strict_duration_bounds=False)


def interval_identity(row): return row['recording_id']


def person(row):
    return {'source_person_code':row.metadata.get('candidate_person_key'),'identity_evidence':row.metadata.get('candidate_identity_status'),
        'session':row.metadata.get('session_label')}
