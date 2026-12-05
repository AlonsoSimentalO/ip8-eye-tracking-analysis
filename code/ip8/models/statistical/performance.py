"""Bounded supplied-recall design, support screen and full-covariance contrasts."""
from decimal import Decimal, InvalidOperation
import numpy as np
import pandas as pd


def recall_score(text):
    """Accept only finite, documented integer points; never repair source values."""
    try:
        value = Decimal(str(text))
    except InvalidOperation as exc:
        raise ValueError('Invalid supplied immediate recall score') from exc
    if not value.is_finite() or not 0 <= value <= 7 or value != value.to_integral_value():
        raise ValueError('Immediate recall requires an integer in 0-7')
    return int(value)


def observed_positions(registry):
    """Derive exposure order from complete captured blocks, before eligibility."""
    data = registry.copy()
    if data.duplicated(['person_alias', 'stimulus']).any():
        raise ValueError('Ambiguous person/stimulus gaze linkage')
    block = ['person_alias', 'phase']
    if not data.groupby(block).size().eq(3).all():
        raise ValueError('Incomplete observed block; do not infer unobserved order')
    if not data.groupby(block).recording_id.nunique().eq(1).all():
        raise ValueError('Block contains multiple recording attempts')
    if data.duplicated(block+['start_us']).any():
        raise ValueError('Tied media onsets cannot establish presentation order')
    data['observed_block_position'] = data.groupby(block).start_us.rank(method='dense').astype(int)
    return data


def score_support(registry, stimuli, minimum=3):
    """Count unique people at exact scores, including unsupported cells."""
    if registry.duplicated(['person_alias', 'stimulus']).any():
        raise ValueError('Repeated person/stimulus would inflate local support')
    output = []
    for stimulus in stimuli:
        for score in range(8):
            cell = registry[(registry.stimulus == stimulus) & (registry.turn_recall == score)]
            counts = {age: int(cell.loc[cell.age_group == age, 'person_alias'].nunique())
                      for age in ['Younger', 'Older']}
            output.append({'stimulus': stimulus, 'turn_recall': score,
                           'Younger': counts['Younger'], 'Older': counts['Older'],
                           'shared': min(counts.values()) >= 1,
                           'supported': min(counts.values()) >= minimum,
                           'at_least_five_each': min(counts.values()) >= 5})
    return output


def performance_design(data, model, cfg):
    """One interaction; context fixed effects and observed presentation controls."""
    older = np.array([r['age_group'] == 'Older' for r in data], dtype=float)
    score = np.array([r['turn_recall']-cfg['score_center'] for r in data], dtype=float)
    names = ['Intercept', 'Older', 'Recall_center4', 'Older_x_Recall']
    values = {'Intercept': np.ones(len(data)), 'Older': older,
              'Recall_center4': score, 'Older_x_Recall': older*score}
    present = [s for s in cfg['stimuli'] if any(r['stimulus'] == s for r in data)]
    if not present:
        raise ValueError('Empty stimulus design')
    for stimulus in present[1:]:
        name = 'Stimulus_'+stimulus
        names.append(name); values[name] = np.array([r['stimulus'] == stimulus for r in data], float)
    names += ['Part2', 'Block_position_center2']
    values['Part2'] = np.array([r['phase'] == 'Part2' for r in data], float)
    values['Block_position_center2'] = np.array([r['observed_block_position']-2 for r in data], float)
    if model != 'N_design':
        for term in ['Support_between_10pp', 'Support_within_10pp']:
            names.append(term); values[term] = np.array([r[term] for r in data], float)
    if model == 'S_abilities':
        for term in ['MRT_z', 'VSM_z']:
            names.append(term); values[term] = np.array([r[term] for r in data], float)
    return np.column_stack([values[n] for n in names]), names


def age_at_score(names, score, center=4):
    vector = np.zeros(len(names))
    vector[names.index('Older')] = 1
    vector[names.index('Older_x_Recall')] = score-center
    return vector


def recall_slope(names, age):
    vector = np.zeros(len(names)); vector[names.index('Recall_center4')] = 1
    if age == 'Older':
        vector[names.index('Older_x_Recall')] = 1
    return vector
