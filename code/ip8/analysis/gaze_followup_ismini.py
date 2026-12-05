"""Time-locked Ismini pupil, landmark and intersection follow-ups."""

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from ip8.analysis.aoi_phase4 import cumulative_visible, visibility_clock
from ip8.analysis.event_gate_report import records
from ip8.analysis.gaze_pupil_stage_a import PUPIL, brightness_sources
from ip8.analysis.gaze_followup_media import RECT
from ip8.features.aoi import polygon_at, visible
from ip8.features.episodes import learning_arrays
from ip8.features.spatial import fuse
from ip8.io.studio_aoi import read_studio_aois
from ip8.models.statistical.association import cluster_ols
from ip8.models.statistical.recall import fraction_effect, fractional_logit, interval
from ip8.studies import Study


POLICIES = ('Strict', 'Flexible')
WINDOWS = ((-.4, -.1), (.3, .9))


def supported_grid(t, data, geometry, weights, valid_movie, rule, brightness, step):
    xy, _, onscreen, _, _ = fuse(data, geometry, rule)
    p = np.column_stack([data[k] for k in PUPIL])
    valid = (np.column_stack([data['validity_left'], data['validity_right']]) <= rule) & np.isfinite(p) & (p > 0)
    n = valid.sum(axis=1)
    pupil = np.divide(np.where(valid, p, 0).sum(axis=1), n, out=np.zeros(len(n)), where=n>0)
    use = onscreen & (n > 0) & valid_movie & (t >= 0)
    wi = np.where(use, weights, 0)
    duration, global_frames, local_frames = brightness
    length = duration // step + 1
    cell = np.clip(t // step, 0, length-1).astype(int)
    counts = np.bincount(cell, weights=wi, minlength=length)
    frame = np.clip(t // 500_000, 0, len(global_frames)-1).astype(int)
    loc = np.zeros(len(t))
    px = np.clip((xy[use] * [160, 90]).astype(int), [0,0], [159,89])
    loc[use] = local_frames[np.maximum(frame[use]-1,0), px[:,1], px[:,0]]
    values = np.column_stack([pupil, np.where(use, xy[:,0], 0), np.where(use, xy[:,1], 0),
                              global_frames[np.maximum(frame-1,0)], loc, n==2])
    sums = np.column_stack([np.bincount(cell, weights=wi*v, minlength=length) for v in values.T])
    return xy, use, wi, cell, counts, sums


def averages(centers, ranges, sums, counts, step):
    lo = centers + np.array([round(a * 1e6 / step) for a, _ in ranges])[:, None]
    hi = centers + np.array([round(b * 1e6 / step) for _, b in ranges])[:, None]
    cumulative = np.r_[0., counts.cumsum()]
    weight = cumulative[hi] - cumulative[lo]
    prefix = np.vstack([np.zeros(sums.shape[1]), sums.cumsum(axis=0)])
    values = np.divide(prefix[hi] - prefix[lo], weight[:,:,None], out=np.full((*weight.shape, sums.shape[1]), np.nan),
                       where=weight[:,:,None]>0)
    return values, np.minimum(weight / ((hi-lo) * step), 1.)


def pupil_matches(grid, bitmask, obj, index, scope, rule, meta):
    _, _, weights, cell, counts, sums = grid
    step = rule['step_ms']*1000
    hit = np.bincount(cell, weights=weights * ((bitmask & (1 << index)) != 0), minlength=len(counts))
    candidates = np.arange(round(.4e6/step), len(counts) - round(.9e6/step))
    poly, active = polygon_at(obj, candidates * step)
    candidates = candidates[active & visible(poly, RECT)]
    vals, support = averages(candidates, WINDOWS, sums, counts, step)
    fraction, residence = averages(candidates, [(-.12,0), (0,.12)], hit[:,None], counts, step)
    # Hit fractions use the same observed-time denominator as the pupil grid.
    suitable = (support.min(axis=0) >= rule['minimum_window_support']) & (residence.min(axis=0) >= .8)
    entry = suitable & (fraction[0,:,0] <= .05) & (fraction[1,:,0] >= .85)
    window_hit, _ = averages(candidates, [(-.4,.9)], hit[:,None], counts, step)
    control = np.flatnonzero(suitable & (window_hit[0,:,0] <= .05))
    used = set()
    latest = -1000
    rows = []
    for i in np.flatnonzero(entry):
        c = candidates[i]
        if c - latest < round(1e6/step):
            continue
        distance = abs(candidates[control] - c) * step/1000
        near = (distance >= 160) & (distance <= rule['maximum_control_delay_ms'])
        j = control[near & np.array([k not in used for k in control], dtype=bool)]
        if not len(j):
            continue
        # Match both pre and post positions and lagged local/global brightness.
        delta = vals[:,j,1:5] - vals[:,i,None,1:5]
        calipers = [rule['position_caliper']]*2 + [rule['brightness_caliper']]*2
        acceptable = (abs(delta) <= calipers).all(axis=(0,2))
        if not acceptable.any():
            continue
        score = ((delta[:,acceptable,:] / calipers)**2).sum(axis=(0,2))
        at = j[acceptable][np.argmin(score)]
        used.add(at)
        latest = c
        contrasts = (vals[1,i]-vals[0,i]) - (vals[1,at]-vals[0,at])
        rows.append({**meta, 'target': scope, 'event_s': c*step/1e6, 'control_s': candidates[at]*step/1e6,
                     'pupil_change_at_entry_mm': vals[1,i,0]-vals[0,i,0],
                     'pupil_change_at_control_mm': vals[1,at,0]-vals[0,at,0],
                     **dict(zip(['pupil_difference_mm','x_shift','y_shift','frame_shift','local_shift','binocular_shift'], contrasts)),
                     'minimum_support': min(support[:,[i,at]].ravel()),
                     **{f'pre_abs_{name}': abs(vals[0,i,j]-vals[0,at,j]) for j,name in enumerate(
                         ['pupil','x','y','frame','local','both'])}})
    return rows, {**meta, 'target': scope, 'entry_grid_points': int(entry.sum()), 'matched_events': len(rows)}


def pupil_approaches(grid, keys, rule, meta):
    """Contrast each questionnaire frame with a preceding local control."""
    _, _, _, _, counts, sums = grid
    step = rule['step_ms']*1000
    rows = []
    for item in keys.itertuples():
        c = round(item.video_time_s*1e6/step)
        control = c-round(1.6e6/step)
        vals, support = averages(np.array([c,control]),WINDOWS,sums,counts,step)
        if support.min()<rule['minimum_window_support']:
            continue
        calipers=[rule['position_caliper']]*2+[rule['brightness_caliper']]*2
        if np.any(abs(vals[:,0,1:5]-vals[:,1,1:5])>calipers):
            continue
        change = vals[1]-vals[0]
        rows.append({**meta,'target':'questionnaire_approach','item':item.item,'event_s':c*step/1e6,
                     'control_s':control*step/1e6,'pupil_change_at_entry_mm':change[0,0],
                     'pupil_change_at_control_mm':change[1,0],
                     **dict(zip(['pupil_difference_mm','x_shift','y_shift','frame_shift','local_shift','binocular_shift'],
                                change[0]-change[1])),
                     'minimum_support':support.min()})
    return rows


def turns_metrics(episode, xy, observed, weights, t, hit, route_bit, keys, protocol, policy):
    rows = []
    for item in keys.itertuples():
        for shift in (0., -protocol['clock_shift_seconds'], protocol['clock_shift_seconds'],protocol['later_approach_seconds']):
            lo = (item.video_time_s + shift - protocol['before_seconds'])*1e6
            hi = (item.video_time_s + shift + protocol['after_seconds'])*1e6
            w = np.maximum(0., np.minimum(hi,t+weights) - np.maximum(lo,t))
            keep = observed & (w > 0)
            support = w[keep].sum()/(hi-lo)
            rms = road = np.nan
            if keep.any():
                x, ww = xy[keep], w[keep]
                center = np.average(x, axis=0, weights=ww)
                rms = np.sqrt(np.average(((x-center)**2).sum(axis=1), weights=ww))
                road = np.average((hit[keep] & route_bit) > 0, weights=ww)
            rows.append({**episode, 'policy': policy, 'item': item.item, 'shift_s': shift, 'window_support': support,
                         'global_RMS_window': rms, 'road_hit_share': road})
    return rows


def measure(root, cfg, stage_cfg, media, reader, track, frames):
    mixed_file = root / cfg['mixed_aoi']
    cohort = reader('prepared', 'learning_episodes.parquet').query('policy == "Strict" and condition == "M"')
    source = root / stage_cfg['ismini_native_registry'] / 'Strict/episode_registry.parquet'
    track(source)
    sizes = pd.read_parquet(source, columns=['media_interval_id','samples'])
    cohort = cohort.merge(sizes, on='media_interval_id', validate='one_to_one')
    if len(cohort)!=161:
        raise ValueError('Unexpected Mixed gaze episode registry')
    objects = {}
    for stimulus, name in media['definitions'].items():
        track(root / name)
        objects[stimulus] = {obj['name']: obj for obj in read_studio_aois(root/name)}
    # Use the existing pipeline's brightness definition and physical viewport.
    brightness = brightness_sources(root, stage_cfg, track)
    events, inventory, windows, approach, facade = [], [], [], [], []
    facade_clocks = {}
    pupil_targets = {'P1M': cfg['targets'], 'P2M': ['B1','B3','B6','B7']}
    for episode, recording, native in learning_arrays(Study(root,'ismini'),records(cohort),track,extra_columns=PUPIL):
        asset = mixed_file / 'sample_masks' / (episode['media_interval_id'] + '.npz')
        track(asset)
        with np.load(asset) as file:
            mask = dict(file.items())
        np.testing.assert_array_equal(native['recording_time_us'], mask['recording_time_us'])
        stimulus = episode['stimulus']
        t = mask['movie_time_us']
        duration = brightness[stimulus][0]
        weights = np.maximum(0,np.minimum(mask['source_support_us'],duration-t))
        names = mask['aoi_names'].tolist()
        facade_name = cfg['facade_comparison'][stimulus]
        if stimulus not in facade_clocks:
            facade_clocks[stimulus] = visibility_clock(objects[stimulus][facade_name],RECT,duration,1000)
        clock = facade_clocks[stimulus]
        for policy, code in media['policies'].items():
            grid = supported_grid(t,native,recording.geometry,weights,mask['domain'],code,
                                  brightness[stimulus],cfg['pupil']['step_ms']*1000)
            meta = {k:episode[k] for k in ['media_interval_id','person_alias','stimulus','age_group','turn_recall']}
            hit = mask[policy+'_hit_bits']
            for name in pupil_targets[stimulus]:
                kept, counts = pupil_matches(grid,hit,objects[stimulus][name],names.index(name),name,
                                             cfg['pupil'],{**meta,'policy':policy})
                events.extend(kept)
                inventory.append(counts)
            keys = frames[frames.stimulus.eq(stimulus)]
            approach.extend(pupil_approaches(grid,keys,cfg['pupil'],{**meta,'policy':policy}))
            windows.extend(turns_metrics(meta,grid[0],mask[policy+'_observed'],weights,t,hit,
                                         1<<names.index('Route'),keys,cfg['turns'],policy))
            item = keys[keys.item.eq(5 if stimulus=='P1M' else 2)].iloc[0]
            begin = (item.video_time_s-cfg['turns']['before_seconds'])*1e6
            end = (item.video_time_s+cfg['turns']['after_seconds'])*1e6
            visible_time = cumulative_visible(clock,end)-cumulative_visible(clock,begin)
            left = np.maximum(t,begin)
            right = np.maximum(left,np.minimum(t+weights,end))
            w = cumulative_visible(clock,right)-cumulative_visible(clock,left)
            observed = w[mask[policy+'_observed']].sum()
            dwell = w[(hit & (1<<names.index(facade_name)))!=0].sum()
            if not 0<=dwell<=observed+1e-7 or not observed<=visible_time+1e-7:
                raise ValueError('Façade support does not reconcile')
            facade.append({**meta,'policy':policy,'aoi_name':facade_name,'item':int(item['item']),
                           'phase':episode['phase'],'observed_block_position':episode['observed_block_position'],
                           'visible_seconds':visible_time/1e6,'observed_seconds':observed/1e6,
                           'local_coverage':observed/visible_time if visible_time else np.nan,
                           'dwell_fraction':dwell/observed if observed else np.nan})
    return tuple(pd.DataFrame(table) for table in (events,inventory,windows,approach,facade))


def pupil_models(events):
    results = []
    for (policy, stimulus), group in events.groupby(['policy','stimulus']):
        distinct = list(group.groupby('target'))
        if len(distinct)>1:
            distinct.insert(0,('pooled_named_regions',group))
        for target, rows in distinct:
            groups = rows.person_alias.to_numpy()
            n = len(np.unique(groups))
            meta = dict(policy=policy,stimulus=stimulus,target=target,people=n,pairs=len(rows))
            for adjusted in (False,True):
                x = np.ones((len(rows),1))
                if adjusted:
                    x = np.column_stack([x,rows[['x_shift','y_shift','frame_shift','local_shift','binocular_shift']]])
                if n < 15 or np.linalg.matrix_rank(x)<x.shape[1]:
                    results.append({**meta,'adjusted':adjusted,'status':'insufficient_support'})
                    continue
                y = rows.pupil_difference_mm.to_numpy(float)
                model = cluster_ols(x,y,groups)
                contrast = interval(model['beta'][0],np.eye(x.shape[1])[0],model['cov'],n-1)
                results.append({**meta,'adjusted':adjusted,'status':'estimated',**contrast})
    out = pd.DataFrame(results)
    for _, group in out.query('adjusted and status == "estimated" and target != "pooled_named_regions"').groupby('policy'):
        out.loc[group.index,'holm_p'] = multipletests(group.p_value,method='holm')[1]
    return out


def answers(responses, people, fields, keys, cohort, directions):
    wanted = {f'ismini:{stim}{lang}':stim for stim in directions for lang in ('','_DE')}
    schema = fields[fields.survey_key.isin(wanted) & fields.column_index.isin(range(26,39,2))]
    if not (len(schema)==28 and schema.question_text.str.fullmatch(r'(?:Image|Bilder)\s+[1-7]',case=False).all()):
        raise ValueError('Unexpected immediate-question fields')
    links = people[people.role.eq('primary') & people.survey_key.isin(wanted)]
    table = responses.merge(schema[['field_id']], on='field_id',validate='many_to_one')
    table = table.merge(links[['response_key','person_alias']],on='response_key',validate='many_to_one')
    table['stimulus'] = table.survey_key.map(wanted)
    table['item'] = (table.column_index-24)//2
    codes = {'left':'left','links':'left','right':'right','rechts':'right','straight':'straight','geradeaus':'straight',
             "i don't know":'unknown','ich weiss es nicht':'unknown'}
    table['said'] = table.value_source.str.lower().str.replace(r'^[a-d]\.\s*','',regex=True).map(codes)
    if table.said.isna().any() or not table.groupby(['person_alias','stimulus']).size().eq(7).all():
        raise ValueError('Unmapped responses or duplicate immediate response')
    table['correct'] = [int(x==directions[s][i-1]) for x,s,i in zip(table.said,table.stimulus,table.item)]
    totals = table.groupby(['person_alias','stimulus']).correct.sum().rename('video_scored_total')
    compare = cohort.merge(totals,on=['person_alias','stimulus'],validate='one_to_one')
    if len(compare)!=len(cohort) or not compare.video_scored_total.eq(compare.turn_recall).all():
        raise ValueError('Outcome-blind video inference did not reproduce the supplied linked totals')
    linked = table.merge(compare[['media_interval_id','person_alias','stimulus']],on=['person_alias','stimulus'],validate='many_to_one')
    linked = linked.merge(keys[['stimulus','item','video_time_s']],on=['stimulus','item'],validate='many_to_one')
    return linked[['media_interval_id','item','correct']], compare


def turn_models(windows, cohort):
    results = []
    for (policy, shift), rows in windows.groupby(['policy','shift_s']):
        for support in (.5,.8):
            data = rows[rows.window_support.ge(support)].copy()
            data = data.merge(cohort[['media_interval_id','policy','rms_spatial_dispersion','global_eligible','observed_block_position','phase']],
                              on=['media_interval_id','policy'],validate='many_to_one')
            for feature, step in [('global_RMS_window',.05),('road_hit_share',.10),('rms_spatial_dispersion',.05),
                                  ('window_RMS_common_eligibility',.05)]:
                current = data
                if feature in ('rms_spatial_dispersion','window_RMS_common_eligibility'):
                    current = data[data.global_eligible]
                rows_x = current.assign(turn_key=current.stimulus+':'+current.item.astype(str))
                x = pd.DataFrame({'Intercept':1.,'Older':rows_x.age_group.eq('Older').astype(float),
                                  'Part2':rows_x.phase.eq('Part2').astype(float),
                                  'position':rows_x.observed_block_position-2,'support':rows_x.window_support})
                x = x.join(pd.get_dummies(rows_x.turn_key,drop_first=True,dtype=float))
                term = 'global_RMS_window' if feature=='window_RMS_common_eligibility' else feature
                x['feature'] = (rows_x[term]-rows_x[term].mean())/step
                vals = x.to_numpy(float)
                diag, model = fractional_logit(vals,rows_x.correct.to_numpy(),rows_x.person_alias.to_numpy(), True)
                meta = dict(policy=policy,shift_s=shift,support=support,feature=feature,increment=step,items=len(rows_x),
                            episodes=rows_x.media_interval_id.nunique(),people=rows_x.person_alias.nunique())
                results.append({**meta,**diag,**(fraction_effect(vals,model,x.shape[1]-1,100) if model else {})})
    table = pd.DataFrame(results)
    mask = table.policy.eq('Strict') & table.shift_s.eq(0) & table.support.eq(.5) & table.feature.isin(['global_RMS_window','road_hit_share'])
    table.loc[mask,'holm_p'] = multipletests(table.loc[mask,'p_value'],method='holm')[1]
    return table


def age_models(pairs, mixed, facade):
    """Exact-score age contrasts for P1:B6, on native Mixed and transferred Realistic."""
    estimates, overlap = [], []
    samples = [('P1_Mixed_full',mixed[mixed.stimulus.eq('P1M')]),
               ('P2_Mixed_facade_comparator',mixed[mixed.stimulus.eq('P2M')]),
               ('P1_Mixed_local_approach',facade[facade.stimulus.eq('P1M') & facade.visible_seconds.ge(1)]),
               ('P2_Mixed_local_approach',facade[facade.stimulus.eq('P2M') & facade.visible_seconds.ge(1)])]
    base = pairs.query('aoi_id == "P1:B6" and scenario == "nominal" and eligible_M and eligible_R')
    for render in ('M','R'):
        cols = ['phase','observed_block_position','turn_recall','local_coverage','dwell_fraction']
        sample = base[['person_alias','age_group','policy']+[f'{col}_{render}' for col in cols]]
        samples.append(('Mixed_paired' if render=='M' else 'Realistic_paired',
                        sample.rename(columns={f'{col}_{render}':col for col in cols})))
    for source, frame in samples:
        for policy, threshold in [(p,c) for p in POLICIES for c in (.5,.8)]:
            data = frame[frame.policy.eq(policy) & frame.local_coverage.ge(threshold)].copy()
            data['age'] = data.age_group.eq('Older').astype(int)
            data['recall_center'] = data.turn_recall - 5
            # Preserve the original real-support rule before estimating exact-score contrasts.
            counts = data.groupby(['turn_recall','age_group']).person_alias.nunique().unstack(fill_value=0).reindex(columns=['Younger','Older'],fill_value=0)
            shared = counts[counts.min(axis=1).ge(3)].index
            for score, row in counts.iterrows():
                overlap.append(dict(source=source,policy=policy,threshold=threshold,recall=score,used=score in shared,**row.to_dict()))
            meta = dict(source=source,policy=policy,threshold=threshold,shared_scores=','.join(map(str,shared)))
            for omit in [None,*shared]:
                keep = data[data.turn_recall.isin(shared) & data.turn_recall.ne(omit)]
                if keep.person_alias.nunique()<12 or keep.age.nunique()!=2 or not len(shared):
                    estimates.append({**meta,'omitted_score':omit,'people':len(keep),'status':'insufficient_support'})
                    continue
                x = pd.DataFrame({'Intercept':1.,'Older':keep.age,'coverage':keep.local_coverage,
                                  'Part2':keep.phase.eq('Part2').astype(float),
                                  'position':keep.observed_block_position})
                x = x.join(pd.get_dummies(keep.turn_recall,drop_first=True,dtype=float))
                x = x.loc[:,x.nunique().gt(1) | (x.columns=='Intercept')]
                vals = x.to_numpy(float)
                if np.linalg.matrix_rank(vals)<vals.shape[1]:
                    estimates.append({**meta,'omitted_score':omit,'people':len(keep),'status':'rank_deficient'})
                    continue
                model = cluster_ols(vals,100*keep.dwell_fraction.to_numpy(),keep.person_alias.to_numpy())
                j = x.columns.get_loc('Older')
                effect = interval(model['beta'][j], np.eye(x.shape[1])[j],model['cov'],len(keep)-1)
                estimates.append({**meta,'omitted_score':omit,'people':len(keep),'status':'estimated',**effect})
    return pd.DataFrame(estimates),pd.DataFrame(overlap)
