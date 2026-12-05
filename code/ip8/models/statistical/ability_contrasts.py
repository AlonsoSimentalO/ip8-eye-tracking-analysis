"""Common-score support and conditional age vectors, separate from model fitting."""
import numpy as np
from scipy.spatial import Delaunay, QhullError


def support(profiles, people, radius, minimum=3):
    """Count each human alias once and reject joint convex-hull extrapolation."""
    if people.person_alias.duplicated().any():
        raise ValueError('Support requires unique people, not repeated episodes')
    profiles = np.asarray(profiles, float).reshape(-1, 2)
    result = []
    counts, hulls = {}, {}
    for age in ['Younger', 'Older']:
        x = people.loc[people.age_group == age, ['MRT40', 'VSM24']].to_numpy(float)
        counts[age] = (np.max(np.abs(profiles[:, None, :]-x[None, :, :]), axis=2) <= radius).sum(axis=1)
        if len(np.unique(x, axis=0)) < 3:
            hulls[age] = np.zeros(len(profiles), bool)
            continue
        try:
            hulls[age] = Delaunay(np.unique(x, axis=0)).find_simplex(profiles, tol=1e-10) >= 0
        except QhullError:
            hulls[age] = np.zeros(len(profiles), bool)
    for i, profile in enumerate(profiles):
        result.append({'MRT40': float(profile[0]), 'VSM24': float(profile[1]), 'radius_points': radius,
                       'Younger_people': int(counts['Younger'][i]), 'Older_people': int(counts['Older'][i]),
                       'inside_Younger_hull': bool(hulls['Younger'][i]), 'inside_Older_hull': bool(hulls['Older'][i]),
                       'supported': bool(all(counts[a][i] >= minimum and hulls[a][i] for a in counts))})
    return result


def anchor(profiles, scaling):
    """Medoid of supported actual score pairs; no gaze measurement enters selection."""
    p = np.asarray(profiles, float).reshape(-1, 2)
    if not len(p): return None
    scale = np.array([scaling[f]['sample_sd'] for f in ['MRT40', 'VSM24']])
    distance = np.linalg.norm((p[:, None, :]-p[None, :, :])/scale, axis=2).sum(axis=1)
    i = sorted(range(len(p)), key=lambda j: (distance[j], p[j, 0], p[j, 1]))[0]
    return p[i]


def age_vector(names, model, mrt, vsm, scaling):
    """Population fixed-effect age difference at equal scores, quality and design."""
    vector = np.zeros(len(names)); vector[names.index('Older')] = 1
    if model == 'M4_age_MRT':
        vector[names.index('Older_x_MRT')] = (mrt-scaling['MRT40']['mean'])/scaling['MRT40']['sample_sd']
    elif model == 'M5_age_VSM':
        vector[names.index('Older_x_VSM')] = (vsm-scaling['VSM24']['mean'])/scaling['VSM24']['sample_sd']
    else: raise ValueError('Age-by-ability model required')
    return vector
