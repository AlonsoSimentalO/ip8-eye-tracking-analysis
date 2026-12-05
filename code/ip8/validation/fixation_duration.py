"""Mean-duration arithmetic and event-set diagnostics, without detector tuning."""
import numpy as np
from ip8.features.events import continuity, runs_of_labels


def candidate_events(labels, t, mask, eye_state, gap_us=5000):
    """Reconstruct the frozen detector's event table from its cached labels."""
    events = []
    for a, b in continuity(t, mask, eye_state, gap_us):
        for i, j, code in runs_of_labels(labels[a:b], t[a:b]):
            i += a
            j += a
            events.append({"start": i, "stop": j, "type": code,
                           "duration_ms": float((t[j-1]-t[i])/1000),
                           "censored": bool(i <= a+4 or j >= b-4)})
    return events


def duration_summary(events):
    """One event, one contribution; sample-row weighting is a different estimand."""
    durations = np.asarray([e['duration_ms'] for e in events], dtype=float)
    if not len(durations):
        return {"events": 0, "mean_ms": None, "median_ms": None,
                "sd_ms": None, "minimum_ms": None, "maximum_ms": None}
    if not np.isfinite(durations).all() or (durations < 0).any():
        raise ValueError('Nonfinite or negative event duration')
    return {"events": len(events), "mean_ms": float(durations.mean()),
            "median_ms": float(np.median(durations)),
            "sd_ms": float(durations.std(ddof=1)) if len(durations) > 1 else None,
            "minimum_ms": float(durations.min()), "maximum_ms": float(durations.max())}


def reference_qualification(refs, t, mask, eye_state):
    """Same complete support and 10-ms context sensitivity as the previous gate."""
    safe = np.zeros(len(t), dtype=bool)
    for a, b in continuity(t, mask, eye_state):
        safe[a:b] = (t[a:b] >= t[a]+10000) & (t[a:b] <= t[b-1]-10000)
    return [e for e in refs if not e['censored'] and safe[e['start']:e['stop']].all()
            and len(np.unique(eye_state[e['start']:e['stop']])) == 1]


def aggregate_comparison(candidate, reference):
    c = duration_summary(candidate)
    r = duration_summary(reference)
    result = {'candidate_'+k: v for k, v in c.items()}
    result.update({'reference_'+k: v for k, v in r.items()})
    error = c['mean_ms']-r['mean_ms'] if c['mean_ms'] is not None and r['mean_ms'] else None
    result.update(error_ms=error, absolute_error_ms=abs(error) if error is not None else None,
                  relative_error_percent=100*error/r['mean_ms'] if error is not None else None,
                  absolute_relative_error_percent=100*abs(error)/r['mean_ms'] if error is not None else None,
                  candidate_reference_count_ratio=c['events']/r['events'] if r['events'] else None)
    return result


def aggregate_gate(rows, targets):
    """Every predefined aggregate target must pass; undefined comparisons fail."""
    errors = np.asarray([r['absolute_error_ms'] for r in rows], dtype=float)
    relative = np.asarray([r['absolute_relative_error_percent'] for r in rows], dtype=float)
    good = bool(len(rows) and np.isfinite(errors).all() and np.isfinite(relative).all())
    result = {'segments': len(rows), 'defined': good}
    for name, array, operation in [
        ('median_absolute_error_ms', errors, np.median),
        ('maximum_absolute_error_ms', errors, np.max),
        ('median_absolute_relative_error_percent', relative, np.median),
        ('maximum_absolute_relative_error_percent', relative, np.max)]:
        value = float(operation(array)) if good else None
        result[name] = value
        result[name+'_target'] = targets[name]
        result[name+'_pass'] = bool(good and value <= targets[name])
    result['pass'] = bool(good and all(v for k, v in result.items() if k.endswith('_pass')))
    return result
