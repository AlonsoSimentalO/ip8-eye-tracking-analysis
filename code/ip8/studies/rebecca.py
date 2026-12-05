from ip8.schemas.core import Recording
from .release import native_path


def record(study, row, index):
    geometry={k:row[k] for k in ['display_width_px','display_height_px','tracking_width_mm','tracking_height_mm']}
    return Recording(study.name,'RE',row['recording_id'],row['recording_alias'],row['participant_id'],row['database_valid'],row['samples'],
        study.base/'original_data/GazeData'/(row['recording_id']+'.tgd'),study.base/native_path(row['output']),row['studio_version'],geometry,row)


def interval_identity(row): return row['recording_key'].split(':')[-1]


def person(row):
    return {'source_person_code':None,'identity_evidence':'exact source-code identity in EVE/native linkage sidecar; biological identity not independently verified',
        'session':None}
