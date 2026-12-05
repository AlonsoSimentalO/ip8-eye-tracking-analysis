"""Evaluate a frozen dynamic-stimulus detector on Ismini event pairs and K."""

from collections import Counter
import importlib.metadata

import numpy as np
import pandas as pd

from ip8.analysis.gaze_k_stage_a import candidate_matches, error_summary, event_key, strict_vectors
from ip8.analysis.rebecca_rq3_phase3 import save_table
from ip8.features.events import angle, classify, projection, runs_of_labels
from ip8.io.tables import load_json
from ip8.validation.event_metrics import reference_events
from ip8.visualization.phase4 import setup


def reference_keys(times, vectors, events, stage):
    look = stage.set_index(['source_fixation', 'saccade_index', 'next_fixation'], drop=False, verify_integrity=True)
    pairs = []
    for first, motion, last, *_ in strict_vectors(vectors, events, (times, 5000)):
        index = tuple(event['reference_index'] for event in (first, motion, last))
        if index in look.index:
            pairs.append((tuple(event_key(event) for event in (first, motion, last)), look.loc[index]))
    if len(pairs) != len(stage):
        raise ValueError('Qualified triplets differ from the frozen Stage A inventory')
    return pairs


def compute(times, vectors, labels, scale):
    period = np.median(np.diff(times))
    events = [{'start': a, 'stop': b, 'type': code, 'censored': a == 0 or b == len(times)}
              for a, b, code in runs_of_labels(labels, times)]
    detected = {}
    for first, motion, last, origin, left, right in strict_vectors(vectors, events, (times, 5000)):
        amplitude = float(angle(left - origin, right - origin))
        duration = (times[first['stop'] - 1] - times[first['start']] + period) / 1000
        k = ((duration - scale.duration_mean_ms) / scale.duration_sd_ms
             - (amplitude - scale.amplitude_mean_deg) / scale.amplitude_sd_deg)
        elapsed = (times[first['start']] - times[0]) / (times[-1] - times[0] + period)
        detected[tuple(event_key(event) for event in (first, motion, last))] = dict(
            candidate_amplitude_deg=amplitude, candidate_duration_ms=duration, candidate_k=k,
            candidate_bin=min(10, int(elapsed * 10) + 1))
    return detected


def summarize(inventory, matched, bins, cfg):
    pair_threshold = cfg['native_transfer_gate']
    shape = cfg['ismini_dynamic_followup']
    summaries = []
    eligible = inventory.query('split == "heldout"')
    for (name, policy), part in eligible.groupby(['detector', 'policy']):
        observed = matched.query('split == "heldout" and detector == @name and policy == @policy')
        success = part.matched_pairs.sum()
        reference = part.reference_pairs.sum()
        candidates = part.candidate_pairs.sum()
        errors = error_summary(observed.reference_amplitude_deg, observed.candidate_amplitude_deg)
        recall, precision = success / reference, success / candidates if candidates else 0
        clips = bins.query('split == "heldout" and detector == @name and policy == @policy')
        supported_reference = clips[clips.reference_supported]
        comparable = supported_reference[supported_reference.candidate_supported]
        eligible_share = len(comparable) / len(supported_reference)
        stable = comparable.abs_k_difference.le(shape['max_bin_mean_difference_z']).sum()
        stable_share = stable / len(comparable) if len(comparable) else 0.
        pair_gate = (recall >= pair_threshold['minimum_pair_recall'] and precision >= pair_threshold['minimum_pair_precision']
                     and errors.get('median_absolute_error_deg', np.inf) <= pair_threshold['median_error_deg']
                     and errors.get('p95_absolute_error_deg', np.inf) <= pair_threshold['p95_error_deg'])
        shape_gate = (eligible_share >= shape['minimum_reference_bin_coverage']
                      and stable_share >= shape['minimum_stable_comparable_bin_fraction'])
        summaries.append({'detector': name, 'policy': policy, 'reference_pairs': int(reference),
                          'candidate_pairs': int(candidates), 'matched_pairs': int(success), 'pair_recall': recall,
                          'pair_precision': precision, **errors, 'reference_bins_with_minimum': len(supported_reference),
                          'comparable_bins': len(comparable), 'reference_bin_coverage': eligible_share,
                          'comparable_bins_within_025': int(stable), 'stable_comparable_bin_fraction': stable_share,
                          'median_absolute_K_difference': comparable.abs_k_difference.median(),
                          'p95_absolute_K_difference': comparable.abs_k_difference.quantile(.95),
                          'pair_gate_passed': bool(pair_gate), 'shape_gate_passed': bool(shape_gate)})
    return pd.DataFrame(summaries)


def dynamic_audit(root, out, cfg, track, prior):
    choice = cfg['ismini_dynamic_followup']
    source = cfg['ismini_event_reference']
    stage_policy = load_json(prior(choice['stage_a_reference'], 'protocol.json'))
    for field in ('policies', 'pair_coverage', 'native_transfer_gate'):
        if cfg[field] != stage_policy[field]:
            raise ValueError('Follow-up altered a frozen Stage A gate or policy')
    manifest = load_json(prior(source, 'references/reference_manifest.json'))
    protocol = load_json(prior(source, 'protocol_before_detector_validation.json'))
    stages = pd.read_parquet(prior(choice['stage_a_reference'], 'historical_k_pilot_pairs.parquet'))
    scales = pd.read_parquet(prior(choice['stage_a_reference'], 'historical_k_pilot_scaling.parquet')).set_index('policy')
    previous = pd.read_parquet(prior(choice['stage_a_reference'], 'heldout_agreement.parquet'))
    matches = pd.read_parquet(prior(source, 'event_matches.parquet'))
    detectors = (choice['baseline'], choice['candidate'])
    candidate_config = next(item for item in protocol['detectors'] if item['name'] == choice['candidate'])
    candidate_config = {k: v for k, v in candidate_config.items() if k != 'name'}
    if candidate_config['kind'] != 'remodnav':
        raise ValueError('The follow-up requires the frozen dynamic-stimulus detector')
    inventory, paired, temporal = [], [], []
    warnings = Counter()
    minimum = cfg['pair_coverage']['minimum_per_temporal_bin']
    for meta in manifest['segments']:
        with np.load(prior(source, 'references/' + meta['file'])) as opened:
            data = dict(opened.items())
        times = data['recording_time_us']
        refs = reference_events(data)
        part, alias = meta['part'], meta['recording_alias']
        episode = part + '_' + alias
        for policy, rules in cfg['policies'].items():
            vectors = projection(data, meta['geometry'], rules['max_validity'])
            stage = stages.query('episode == @episode and policy == @policy')
            split = 'heldout' if meta['candidate_person'] in protocol['reference_heldout_people'] else 'discovery'
            if not stage.split.eq(split).all():
                raise ValueError('Held-out membership differs from the original split')
            keys = reference_keys(times, vectors, refs, stage)
            for detector in detectors:
                with np.load(prior(source, f'reference_predictions/{episode}_{policy}_{detector}.npz')) as opened:
                    labels = opened['labels']
                if detector == choice['candidate']:
                    rerun, _, _, logs = classify(times, *vectors[:4], **candidate_config)
                    np.testing.assert_array_equal(rerun, labels)
                    warnings.update({'numpy_deprecation': sum(log.startswith('numpy.core is deprecated') for log in logs),
                                     'other': sum(not log.startswith('numpy.core is deprecated') for log in logs)})
                mapping = candidate_matches(matches.query('part == @part and recording_alias == @alias '
                                                           'and version == @policy and detector == @detector'))
                detected = compute(times, vectors, labels, scales.loc[policy])
                context = {'episode': episode, 'policy': policy, 'detector': detector, 'split': split,
                           'person_alias': meta['candidate_person']}
                linked = 0
                for triple, old in keys:
                    move = detected.get(tuple(mapping.get(event) for event in triple))
                    if move is not None:
                        linked += 1
                        paired.append({**context, 'source_fixation': old.source_fixation, 'saccade_index': old.saccade_index,
                                       'reference_amplitude_deg': old.amplitude_deg, 'reference_duration_ms': old.duration_ms,
                                       'reference_k': old.k_fixed_pilot_reference, 'reference_bin': old.bin, **move})
                inventory.append({**context, 'reference_pairs': len(keys), 'candidate_pairs': len(detected), 'matched_pairs': linked,
                                  'samples_labeled_pursuit': int((labels == 3).sum())})
                found = pd.DataFrame(list(detected.values()), columns=['candidate_k', 'candidate_bin'])
                for n in range(1, 11):
                    old = stage.loc[stage.bin.eq(n), 'k_fixed_pilot_reference']
                    new = found.loc[found.candidate_bin.eq(n), 'candidate_k']
                    temporal.append({**context, 'bin': n, 'reference_pairs': len(old), 'candidate_pairs': len(new),
                                     'reference_supported': len(old) >= minimum, 'candidate_supported': len(new) >= minimum,
                                     'reference_mean_k': old.mean(), 'candidate_mean_k': new.mean(),
                                     'abs_k_difference': abs(old.mean() - new.mean())})
    counts, pairs, bins = (pd.DataFrame(values) for values in (inventory, paired, temporal))
    if len(counts) != 56 or len(bins) != 560:
        raise ValueError('Incomplete detector, policy and segment inventory')
    summary = summarize(counts, pairs, bins, cfg)
    baseline = summary[summary.detector.eq(choice['baseline'])].set_index('policy')
    baseline_frozen = previous[previous.comparison.eq('native_detected_events')].set_index('policy').loc[baseline.index]
    for field in ('pair_recall','pair_precision','median_absolute_error_deg','p95_absolute_error_deg'):
        np.testing.assert_allclose(baseline[field], baseline_frozen[field], rtol=0, atol=1e-12)
    for name, table in [('heldout_summary', summary), ('segment_pair_counts', counts), ('matched_event_pairs', pairs),
                        ('temporal_K_agreement', bins)]:
        save_table(out, name, table)
    plt, save = setup(out)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (policy, group) in zip(axes, summary.groupby('policy')):
        fields = ['pair_recall','pair_precision','reference_bin_coverage','stable_comparable_bin_fraction']
        for i, row in enumerate(group.itertuples()):
            name = 'Frozen I-VT' if row.detector == choice['baseline'] else 'REMoDNaV'
            ax.bar(np.arange(4)+(i-.5)*.33, [100*getattr(row,k) for k in fields], width=.33, label=name)
        ax.scatter(np.arange(4), [80,80,80,90], color='#222222', marker='_', s=90, label='Gate')
        ax.set(ylim=(0,105), title=policy, ylabel='Held-out agreement (%)', xticks=range(4),
               xticklabels=['Pair recall','Pair precision','K bin coverage','K bin stability'])
        ax.legend(fontsize=8)
    fig.suptitle('Ismini | Complete event sequences and K on 10 held-out segments')
    save(fig, '01_event_pair_and_K_gates')
    admitted = summary[summary.detector.eq(choice['candidate'])]
    passed = bool((admitted.pair_gate_passed & admitted.shape_gate_passed).all())
    return {'segments': len(manifest['segments']), 'heldout_people': len(protocol['reference_heldout_people']),
            'dynamic_labels_reproduced': len(manifest['segments']) * len(cfg['policies']),
            'remodnav_version': importlib.metadata.version('remodnav'), 'warnings': dict(warnings),
            'advance_native_Ismini_amplitude_and_K': passed, 'outcome_models_run': False}
