from ip8.schemas.core import Recording
from .release import native_path


def record(study, row, index):
    geometry={k:row[k] for k in ['display_width_px','display_height_px','tracking_width_mm','tracking_height_mm']}
    source=study.base/study.config['native_projects'][row['project']]/'GazeData'/(row['recording_id']+'.tgd')
    return Recording(study.name,row['project'],row['recording_id'],row['recording_alias'],row['participant_id'],row['database_valid'],row['samples'],
        source,study.base/native_path(row['output']),row['studio_version'],geometry,row)


def interval_identity(row): return row['recording_key'].split(':')[-1]


def person(row):
    return {'source_person_code':None,'identity_evidence':'native identity exact; candidate identity in experimental sidecar',
        'session':row.metadata.get('session_label')}
