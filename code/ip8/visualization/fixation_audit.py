"""Matched technical figures for all three input views; no association testing."""
import numpy as np
import pandas as pd
from ip8.visualization.phase4 import setup


def figures(out, cfg):
    plt, save = setup(out)
    d = pd.read_parquet(out/'segment_comparisons.parquet')
    base = d[(d.detector == cfg['candidate']) & (d.reference_set == 'all_complete_reference')]
    versions = ['Strict', 'Flexible', 'Raw']
    colors = {'Strict': '#3978a8', 'Flexible': '#c16c36', 'Raw': '#777777'}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharex=True, sharey=True)
    high = float(max(base.reference_mean_ms.max(), base.candidate_mean_ms.max()))*1.05
    for ax, version in zip(axes, versions):
        rows = base[base.version == version]
        for split, marker in [('discovery', 'o'), ('heldout', '^')]:
            g = rows[rows.split == split]
            ax.scatter(g.reference_mean_ms, g.candidate_mean_ms, marker=marker, color=colors[version], label=split)
        ax.plot([0, high], [0, high], '--', c='black', lw=.7)
        ax.set(title=version, xlabel='Excel complete-event mean (ms)', ylabel='Candidate complete-event mean (ms)')
        ax.legend(fontsize=8)
    fig.suptitle('Same 14 observed segments; all complete reference events, no matched-only selection')
    save(fig, '01_mean_agreement')
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, version in zip(axes, versions):
        r = base[base.version == version]
        ax.scatter((r.reference_mean_ms+r.candidate_mean_ms)/2, r.error_ms, color=colors[version])
        bias, sd = r.error_ms.mean(), r.error_ms.std(ddof=1)
        for y, label in [(0, 'zero'), (bias, 'mean bias'), (bias-1.96*sd, 'descriptive limits'), (bias+1.96*sd, None)]:
            ax.axhline(y, ls='--', lw=.8, label=label)
        ax.set(title=version, xlabel='Average of means (ms)', ylabel='Candidate minus Excel (ms)')
        ax.legend(fontsize=7)
    fig.suptitle('Descriptive agreement: paired parts within seven people, not independent 14-person limits')
    save(fig, '02_bland_altman')
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, version in zip(axes, versions):
        r = base[base.version == version]
        fraction = r.candidate_censored_events/(r.candidate_events+r.candidate_censored_events)
        ax.scatter(r.candidate_reference_count_ratio, fraction*100, color=colors[version])
        ax.axvline(1, ls='--', c='black', lw=.7)
        ax.set(title=version, xlabel='Complete candidate/reference count ratio', ylabel='Candidate events censored (%)')
    fig.suptitle('Event-set composition can change even when matched boundaries are close')
    save(fig, '03_event_count_and_censoring')
    e = pd.read_parquet(out/'event_set_decomposition.parquet')
    order = ['reference_complete_matched', 'reference_complete_unmatched', 'candidate_complete_matched', 'candidate_complete_unmatched', 'candidate_censored']
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    for ax, version in zip(axes, versions):
        for i, group in enumerate(order):
            values = e[(e.version == version) & (e.event_set == group)].mean_ms.dropna()
            ax.scatter(np.full(len(values), i), values, s=16, alpha=.65, color=colors[version])
        ax.set_xticks(range(len(order)), ['Ref matched', 'Ref unmatched', 'Pred matched', 'Pred unmatched', 'Pred censored'], rotation=50, ha='right')
        ax.set(title=version, ylabel='Mean duration of event set per segment (ms)')
    fig.suptitle('Fixed candidate; all fourteen segments retained')
    save(fig, '04_unmatched_duration')
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    detectors = list(d.detector.drop_duplicates())
    for ax, version in zip(axes, versions):
        for i, detector in enumerate(detectors):
            values = d[(d.version == version) & (d.detector == detector) & (d.reference_set == 'all_complete_reference')].relative_error_percent
            ax.scatter(np.full(len(values), i), values, s=12, alpha=.6, color=colors[version])
        ax.axhline(0, c='black', lw=.7)
        ax.set_xticks(range(len(detectors)), [x.replace('IVT_', '').replace('_', ' ') for x in detectors], rotation=60, ha='right', fontsize=8)
        ax.set(title=version, ylabel='Whole-reference mean error (%)')
    fig.suptitle('Detector sensitivity only: no alternative selected to rescue admission')
    save(fig, '05_detector_sensitivity')
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, version in zip(axes, versions):
        r = d[(d.detector == cfg['candidate']) & (d.version == version)]
        p = r.pivot(index=['part', 'recording_alias'], columns='reference_set', values='error_ms')
        ax.scatter(p.all_complete_reference, p.support_qualified_reference, c=colors[version])
        ax.axhline(0, ls='--', c='black', lw=.7)
        ax.axvline(0, ls='--', c='black', lw=.7)
        ax.set(title=version, xlabel='Error vs all complete references (ms)', ylabel='Error vs support-qualified references (ms)')
    fig.suptitle('A support-conditioned reference target is not the whole-segment target')
    save(fig, '06_support_target_comparison')
