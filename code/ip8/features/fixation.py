"""Explicit event-input views with raw candidates retained before cohort selection."""
import numpy as np
from ip8.features.events import classify, projection, continuity
from ip8.features.raw_diagnostics import raw_projection
from ip8.validation.fixation_duration import duration_summary


def detect(data, geometry, detector, version):
    """Run the fixed detector; no episode support or participant selection here."""
    if version == 'Raw':
        gaze, eye, mask, state, xy, _ = raw_projection(data, geometry)
        gap = float('inf')
    else:
        gaze, eye, mask, state, xy = projection(data, geometry, 0 if version == 'Strict' else 1)
        gap = 5000
    options = {k: v for k, v in detector.items() if k != 'name'}
    labels, events, velocity, logs = classify(data['recording_time_us'], gaze, eye, mask, state,
                                             gap_us=gap, **options)
    if logs:
        raise ValueError('Fixed I-VT unexpectedly produced warnings/errors: '+str(logs[:3]))
    t = data['recording_time_us']
    fixations = []
    for ev in events:
        if ev['type'] != 1:
            continue
        a, b = ev['start'], ev['stop']
        duration = float((t[b-1]-t[a])/1000)
        if abs(duration-ev['duration_ms']) > 1e-10 or duration < detector['min_fix_ms']:
            raise ValueError('Fixation arithmetic/minimum-duration invariant failed')
        fixations.append({**ev, 'start_time_us': int(t[a]), 'last_sample_time_us': int(t[b-1]),
                          'samples': b-a,
                          'rows_either_eye_code2_4': int(((data['validity_left'][a:b] > 1) | (data['validity_right'][a:b] > 1)).sum()),
                          'rows_neither_eye_code01': int(((data['validity_left'][a:b] > 1) & (data['validity_right'][a:b] > 1)).sum()),
                          'off_display_rows': int(((xy[a:b] < 0).any(axis=1) | (xy[a:b] > 1).any(axis=1)).sum())})
    complete = [e for e in fixations if not e['censored']]
    all_summary, complete_summary = duration_summary(fixations), duration_summary(complete)
    pieces = continuity(t, mask, state, gap)
    result = {'source_samples': len(t), 'detector_input_rows': int(mask.sum()),
              'input_continuity_runs': len(pieces),
              'complete_fixation_events': len(complete), 'all_fixation_events': len(fixations),
              'censored_fixation_events': len(fixations)-len(complete),
              'censored_fraction': (len(fixations)-len(complete))/len(fixations) if fixations else None,
              'mean_fixation_duration_ms': complete_summary['mean_ms'],
              'mean_including_censored_ms': all_summary['mean_ms'],
              'median_complete_duration_ms': complete_summary['median_ms'],
              'maximum_complete_duration_ms': complete_summary['maximum_ms'],
              'total_complete_fixation_time_ms': float(sum(e['duration_ms'] for e in complete)),
              'all_rows_retained_at_generation': True}
    return labels, fixations, result


def event_bins(events, start_us, stop_us, bins=10):
    """Descriptive mean/count by event midpoint; no temporal-change endpoint."""
    result = []
    complete = [e for e in events if not e['censored']]
    for i, (a, b) in enumerate(zip(np.linspace(start_us, stop_us, bins+1)[:-1],
                                  np.linspace(start_us, stop_us, bins+1)[1:]), 1):
        local = [e for e in complete if a <= (e['start_time_us']+e['last_sample_time_us'])/2 < b]
        result.append({'bins': bins, 'bin': i, 'complete_events': len(local),
                       'mean_event_duration_ms': duration_summary(local)['mean_ms']})
    if sum(r['complete_events'] for r in result) != len(complete):
        raise ValueError('Midpoint binning lost an event')
    return result
