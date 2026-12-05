"""Phase5 v3: audit the actual episode mean before conditional model admission."""
from pathlib import Path
import importlib.metadata
import numpy as np
import pandas as pd
from ip8.io.tables import load_json, write_json
from ip8.provenance.store import fingerprint, sha256
from ip8.surveys.sources import file_guard, verify_guard
from ip8.analysis.preparation import write_table
from ip8.analysis.event_gate_report import records, table
from ip8.features.events import projection
from ip8.features.raw_diagnostics import raw_projection
from ip8.validation.event_metrics import reference_events, compare
from ip8.validation.fixation_duration import (
    candidate_events, reference_qualification, duration_summary,
    aggregate_comparison, aggregate_gate)


def run(root, out, cfgpath):
    root, out = Path(root), Path(out)
    cfg = load_json(cfgpath)
    prior, rawprior = root/cfg['reference_run'], root/cfg['raw_reference_run']
    guard = file_guard(root)
    write_json(out/'preservation_before.json', guard)
    inputs, seals = {}, {}

    def track(path):
        inputs[Path(path).relative_to(root).as_posix()] = fingerprint(path)

    track(cfgpath)
    track(root/cfg['detector_config'])
    detectors = load_json(root/cfg['detector_config'])
    for folder in [prior, rawprior, root/cfg['phase4']]:
        track(folder/'run.json')
        seal = load_json(folder/'run.json')
        if seal['status'] != 'complete' or not all(sha256(folder/n) == h for n, h in seal['outputs'].items()):
            raise ValueError('Frozen input seal failed: '+str(folder))
        seals[folder.relative_to(root).as_posix()] = seal['outputs']
    write_json(out/'protocol_before_execution.json', {
        'policy': cfg, 'unchanged_detectors': detectors['detectors'],
        'selection_note': 'Primary detector fixed before this audit; alternatives diagnose sensitivity, not replacements selected to pass.'})
    write_json(out/'environment.json', {'packages': {
        d.metadata['Name']: d.version for d in importlib.metadata.distributions()}})
    track(prior/'references/reference_manifest.json')
    manifest = load_json(prior/'references/reference_manifest.json')
    totals = 0
    all_events, comparisons, matched, sample_checks, decompositions = [], [], [], [], []
    for meta in manifest['segments']:
        path = prior/'references'/meta['file']
        track(path)
        with np.load(path) as z:
            data = {k: z[k] for k in z.files}
        t = data['recording_time_us']
        totals += len(t)
        if not (np.diff(t) > 0).all():
            raise ValueError('Nonincreasing reference clock')
        context = {'person_alias': meta['candidate_person'], 'part': meta['part'],
                   'recording_alias': meta['recording_alias'],
                   'split': 'discovery' if meta['candidate_person'] in detectors['reference_discovery_people'] else 'heldout'}
        refs = [r for r in reference_events(data) if r['type'] == 1]
        complete_refs = [r for r in refs if not r['censored']]
        for ev in refs:
            values = data['GazeEventDuration'][ev['start']:ev['stop']]
            if not np.isfinite(values).all() or np.ptp(values) != 0:
                raise ValueError('Export duration is not constant within fixation event')
            all_events.append({**context, 'version': 'Excel', 'detector': 'historical_Studio_filter',
                               'source': 'reference', **ev})
        for version, maxval in [('Strict', 0), ('Flexible', 1), ('Raw', None)]:
            if maxval is None:
                _, _, mask, state, _, _ = raw_projection(data, meta['geometry'])
                gap = float('inf')
                qualified = complete_refs
            else:
                _, _, mask, state, _ = projection(data, meta['geometry'], maxval)
                gap = 5000
                qualified = reference_qualification(refs, t, mask, state)
            for detector in detectors['detectors']:
                name = detector['name']
                stem = meta['part']+'_'+meta['recording_alias']+'_'+('' if maxval is None else version+'_')+name+'.npz'
                path = (rawprior if maxval is None else prior)/'reference_predictions'/stem
                track(path)
                with np.load(path) as z:
                    labels = z['labels']
                if len(labels) != len(t):
                    raise ValueError('Cached-label length mismatch')
                events = [e for e in candidate_events(labels, t, mask, state, gap) if e['type'] == 1]
                complete = [e for e in events if not e['censored']]
                ctx = {**context, 'version': version, 'detector': name}
                for ev in events:
                    a, b = ev['start'], ev['stop']
                    all_events.append({**ctx, 'source': 'candidate', **ev,
                                       'rows_neither_eye_code01': int(((data['validity_left'][a:b] > 1) & (data['validity_right'][a:b] > 1)).sum()),
                                       'rows_either_eye_code2_4': int(((data['validity_left'][a:b] > 1) | (data['validity_right'][a:b] > 1)).sum())})
                for reference_set, truth in [('all_complete_reference', complete_refs), ('support_qualified_reference', qualified)]:
                    comparisons.append({**ctx, 'reference_set': reference_set,
                                        **aggregate_comparison(complete, truth),
                                        'candidate_censored_events': len(events)-len(complete),
                                        'reference_censored_events': len(refs)-len(complete_refs),
                                        'reference_qualified_fraction': len(qualified)/len(complete_refs) if complete_refs else None,
                                        'candidate_mean_including_censored_ms': duration_summary(events)['mean_ms'],
                                        'reference_mean_including_censored_ms': duration_summary(refs)['mean_ms']})
                # Fixation-only identity matching; actual labels retained for sample F1.
                metrics, pairs = compare(labels, events, data['type'], refs, t, mask)
                sample_checks.append({**ctx, 'samples': len(t), 'supported_samples': int(mask.sum()),
                                      **{k: v for k, v in metrics.items() if k.startswith('fixation_')}})
                matched.extend({**ctx, **p} for p in pairs)
                if name == cfg['candidate']:
                    reference_hits = {p['reference_index'] for p in pairs}
                    candidate_hits = {p['candidate_start'] for p in pairs}
                    sets = {
                        'reference_complete_matched': [r for r in complete_refs if r['reference_index'] in reference_hits],
                        'reference_complete_unmatched': [r for r in complete_refs if r['reference_index'] not in reference_hits],
                        'candidate_complete_matched': [r for r in complete if r['start'] in candidate_hits],
                        'candidate_complete_unmatched': [r for r in complete if r['start'] not in candidate_hits],
                        'candidate_censored': [r for r in events if r['censored']]}
                    for group, group_events in sets.items():
                        decompositions.append({**ctx, 'event_set': group, **duration_summary(group_events)})
        print('MFD audit '+meta['part']+' '+meta['recording_alias']+': cached labels, unchanged settings', flush=True)
    for name, values in [('events', all_events), ('segment_comparisons', comparisons),
                         ('matched_events', matched), ('sample_and_event_agreement', sample_checks),
                         ('event_set_decomposition', decompositions)]:
        write_table(out/name, records(pd.DataFrame(values)))
    d, m = pd.DataFrame(comparisons), pd.DataFrame(matched)
    gate = []
    for (version, reference_set), group in d[d.detector == cfg['candidate']].groupby(['version', 'reference_set']):
        for split, subset in [('all', group), ('heldout', group[group.split == 'heldout'])]:
            g = aggregate_gate(records(subset), cfg['admission_targets'])
            pairs = m[(m.version == version) & (m.detector == cfg['candidate']) & ~m.censored_reference & ~m.censored_candidate]
            if split == 'heldout':
                pairs = pairs[pairs.split == 'heldout']
            duration_error = float(pairs.duration_error_ms.abs().median()) if len(pairs) else None
            g['matched_median_absolute_duration_error_ms'] = duration_error
            g['matched_duration_pass'] = bool(duration_error is not None and duration_error <= cfg['admission_targets']['matched_median_absolute_duration_error_ms'])
            g['pass'] = bool(g['pass'] and g['matched_duration_pass'])
            gate.append({'version': version, 'reference_set': reference_set, 'split': split,
                         'binding_for_admission': version != 'Raw', **g})
    write_table(out/'admission_checks', gate)
    admitted = all(r['pass'] for r in gate if r['binding_for_admission'])
    # Reconstruct the previously published qualified endpoint independently.
    path = prior/'reference_duration_set_comparison.parquet'
    track(path)
    old = pd.read_parquet(path)
    old = old[(old.event_type == 'fixation') & (old.detector == cfg['candidate'])]
    check = d[(d.detector == cfg['candidate']) & (d.reference_set == 'support_qualified_reference') & (d.version != 'Raw')].merge(
        old, on=['part', 'recording_alias', 'person_alias', 'version', 'detector', 'split'])
    reproduction_error = float(np.max(np.abs(check.candidate_mean_ms-check.candidate_uncensored_mean_ms)))
    if len(check) != 28 or reproduction_error > 1e-9:
        raise ValueError('Frozen duration reproduction failed')
    conservation = verify_guard(root, guard)
    seals_ok = all(sha256(root/folder/name) == h for folder, files in seals.items() for name, h in files.items())
    inputs_ok = all(sha256(root/name) == value['sha256'] for name, value in inputs.items())
    if not conservation['passed'] or not seals_ok or not inputs_ok:
        raise ValueError('Input preservation check failed')
    summary = {'stage': 'Phase5 v3 mean fixation duration validation', 'reference_samples': totals,
               'reference_segments': len(manifest['segments']),
               'reference_people': len({r['candidate_person'] for r in manifest['segments']}),
               'gate_passed': admitted, 'new_model_fits': 0,
               'next_action': 'conditionally proceed to full-cohort extraction and modeling' if admitted else 'stop before full-cohort extraction and models: measurement gate not met',
               'matched_duration_is_not_aggregate_equivalence': True,
               'frozen_qualified_mean_reproduction_max_error_ms': reproduction_error,
               'source_preservation': conservation, 'frozen_runs_preserved': seals_ok, 'inputs_unchanged': inputs_ok}
    write_json(out/'source_manifest.json', inputs)
    write_json(out/'summary.json', summary)
    from ip8.visualization.fixation_audit import figures
    figures(out, cfg)
    report(out, cfg, summary, d, pd.DataFrame(gate), pd.DataFrame(decompositions))
    return summary


def report(out, cfg, summary, d, gate, decompositions):
    selected = d[(d.detector == cfg['candidate']) & (d.reference_set == 'all_complete_reference')]
    rows = selected[['version', 'part', 'recording_alias', 'person_alias', 'reference_events',
                     'candidate_events', 'reference_mean_ms', 'candidate_mean_ms', 'error_ms',
                     'relative_error_percent', 'candidate_censored_events']]
    checks = gate[['version', 'reference_set', 'split', 'median_absolute_error_ms',
                   'maximum_absolute_error_ms', 'median_absolute_relative_error_percent',
                   'maximum_absolute_relative_error_percent', 'pass']]
    text = f"""# Ismini RQ1 Phase5 v3: mean fixation duration audit

Date: 2026-11-19. Status: {'ADMITTED for a conditional modeling supplement' if summary['gate_passed'] else 'NOT ADMITTED; stopped before full-cohort extraction or models'}.

## Question and evidence

Can the existing, unchanged native-gaze detector recover **the per-segment mean of complete fixation durations**, rather than only the durations of events that happened to match? Two historical Excel workbooks cover the same seven Older/Mixed people, fourteen segments and {summary['reference_samples']:,} sample rows. C0011/C0012 remain discovery; five other people (ten segments) remain held out. No new detector parameter selection or retuning occurred. These are historical-label references, not physiological ground truth and not younger/other-rendering validation.

The previous gate already compared means of different support-qualified event sets. This audit reproduces that table (maximum candidate-mean difference {summary['frozen_qualified_mean_reproduction_max_error_ms']:.3g} ms), adds the whole-reference endpoint, retains all events and examines omitted/additional/censored sets. It does not claim that those previous means were never calculated.

## Definition and prospective decision

{cfg['endpoint']}. Candidate duration is last-minus-first native timestamp divided by 1000. The historical duration is the constant `GazeEventDuration` on each distinct `FixationIndex`, counted once. Averaging that column over sample rows would duration-weight events and is not mean fixation duration. Exported millisecond rounding and endpoint conventions can cause a few milliseconds of matched-event difference. Censored events are retained and flagged; a complete-event endpoint explicitly leaves them out of its mean.

{cfg['target_rationale']}

Both analytical input views must pass against all complete exported fixations and the support-qualified sensitivity, both all segments and held-out segments: median absolute error <=20 ms and <=10%; maximum <=40 ms and <=20%; matched median absolute duration error <=20 ms. These aggregate admission checks do not replace or retrospectively relax the earlier failed full event-equivalence gate. Protocol/configuration was written before this execution's comparisons or models. Seven previously studied people are not a new independent replication cohort.

Strict/Flexible here identify code-0/code-0+1 **detector inputs**; no Phase4 coverage thresholds or participant/episode eligibility are applied to this technical audit. Raw retains all numerically usable inputs, including invalid/off-display values, without eye-state breaks. All events from every version remain in `events.parquet`. A raw candidate that contains invalid stored numbers is not thereby a valid physiological event. Event detection is nonlinear: applying a validity rule to a finished episode mean cannot undo invalid-input boundary changes.

## Fixed-candidate whole-reference comparisons

{table(rows)}

## Admission checks

{table(checks)}

Raw checks are descriptive, not binding. `admission_checks.csv` contains every target and individual pass/fail flag. Alternative detectors are sensitivity diagnostics and are not selected to rescue admission.

## Why timing agreement alone is insufficient

`matched_events` reports the one-to-one IoU>=0.5 timing comparison. `event_set_decomposition` reports means/counts of matched, unmatched and censored event sets. Mean recovery can fail even with accurate timing on the retained matched events: omission, additional detections, fragmentation and continuity-boundary censoring change the event population. Support-qualified reference means answer a narrower conditional question than the full segment mean.

The six eye-position fields and recording-specific geometry retain their previous independent numerical validation. No video is needed to run this native geometric detector. Exact historical I-VT settings remain unavailable; a candidate using published defaults is not asserted to be Tobii's historical implementation.

## Outputs and figures

- `segment_comparisons.csv/parquet`: all detector/input/reference-set comparisons, counts, errors and censoring.
- `events.csv/parquet`: all reference and candidate fixation events, including censored/invalid-input flags.
- `matched_events.csv/parquet`, `sample_and_event_agreement.csv/parquet`: timing and event identity diagnostics.
- `event_set_decomposition.csv/parquet`: matched/unmatched/censored groups for the fixed candidate.
- `admission_checks.csv/parquet`, `protocol_before_execution.json`, `summary.json`, `source_manifest.json`: decision and reproducibility.
- `figures/01_mean_agreement`, `02_bland_altman`, `03_event_count_and_censoring`, `04_unmatched_duration`, `05_detector_sensitivity`, `06_support_target_comparison`: PNG/SVG/PDF.

## Current decision and limitations

{summary['next_action']}. This audit fitted no association models.
{'Full-cohort modeling remains conditional on the remaining measurement checks.' if summary['gate_passed'] else 'The measurement gate failed, so full-cohort extraction and modeling did not proceed.'}

Reference coverage is limited to Older/Mixed and two ~90-second exports per person. Unobserved intervals/age groups cannot be certified from these exports. Candidate fixation durations remain derivable and may support a differently defined, independently validated analysis; derivability alone is not equivalence to historical whole-episode fixation means. Keep global RMS, grid entropy and temporal RMS results unchanged. No saccadic amplitude, other RQ or training was introduced.

Original data, frozen references and Phase4 results passed integrity checks. See `summary.json`, sealed input manifests and `run.json`. Reproduce with:

```powershell
.venv/Scripts/python.exe -B -m ip8 rq1-fixation-audit --output runs/<new_audit_directory>
```
"""
    (out/'README.md').write_text(text, encoding='utf-8')
