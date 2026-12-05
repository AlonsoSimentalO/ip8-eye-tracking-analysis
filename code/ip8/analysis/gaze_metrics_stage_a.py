"""Stage A entry point and frozen-input tracking for the new gaze metrics."""

from ip8.analysis.rebecca_rq3_phase3 import sealed
from ip8.io.tables import write_json
from ip8.provenance.store import sha256


def run(root, out, cfg, component):
    sources = {}

    def track(path):
        key = path.relative_to(root).as_posix()
        if key not in sources:
            sources[key] = sha256(path)
        return sources[key]

    def prior(folder, name):
        path, digest = sealed(root / folder, name)
        sources[path.relative_to(root).as_posix()] = digest
        return path

    if component == 'pupil':
        from ip8.analysis.gaze_pupil_stage_a import measure_pupils as execute
    elif component == 'ismini-events':
        from ip8.analysis.gaze_k_stage_a import ismini_reference as execute
    elif component == 'ismini-dynamic-events':
        from ip8.analysis.gaze_ismini_dynamic import dynamic_audit as execute
    else:
        from ip8.analysis.gaze_k_stage_a import rebecca_events as execute
    result = execute(root, out, cfg, track, prior)
    if any(sha256(root / key) != value for key, value in sources.items()):
        raise ValueError('Frozen source changed during the Stage A audit')
    write_json(out / 'sources.json', sources)
    write_json(out / 'admission.json', result)
    return result
