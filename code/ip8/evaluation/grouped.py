"""Participant-grouped ridge evaluation with matched baselines."""

import numpy as np
import pandas as pd


def split_participants(people, cfg, strata="age_group"):
    rows = []
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(seed)
        for _, group in people.groupby(strata):
            shuffled = rng.permutation(sorted(group.person_alias))
            for index, alias in enumerate(shuffled):
                rows.append({"repeat": seed, "person_alias": alias, "fold": index % cfg["fold_count"]})
    return pd.DataFrame(rows)


def ridge_predictions(train, test, outcome, alpha, bounds=(0, 7)):
    center = train.mean(axis=0)
    scale = train.std(axis=0)
    active = scale > 1e-12
    a = (train[:, active] - center[active]) / scale[active]
    b = (test[:, active] - center[active]) / scale[active]
    beta = np.linalg.solve(a.T @ a + alpha * np.eye(a.shape[1]), a.T @ (outcome - outcome.mean()))
    raw = outcome.mean() + b @ beta
    return raw, np.clip(raw, *bounds)


def grouped_predictions(data, assignments, base, gaze, cfg, key, outcome, context, bounds, fold_gaze=None):
    if not np.isfinite(base).all() or (fold_gaze is None and not np.isfinite(gaze).all()):
        raise ValueError("Eligible candidate contains nonfinite predictors")
    outcomes = data[outcome].to_numpy(float)
    if not np.isfinite(outcomes).all():
        raise ValueError("Eligible candidate contains nonfinite outcomes")
    frames = []
    for seed, split in assignments.groupby("repeat", sort=False):
        rows = data.merge(split, on="person_alias", validate="many_to_one", sort=False)
        if list(rows[key]) != list(data[key]):
            raise ValueError("Fold linkage reordered episodes")
        for fold in range(cfg["fold_count"]):
            test = rows.fold.eq(fold).to_numpy()
            if not test.any():
                continue
            train = ~test
            test_people = set(rows.person_alias[test])
            train_people = set(rows.person_alias[train])
            if test_people & train_people or len(train_people) < cfg["minimum_people"] * .6:
                raise ValueError("Invalid train/test participant separation")
            fold_values = gaze if fold_gaze is None else fold_gaze(train, seed, fold)
            full = np.column_stack([base, fold_values])
            if not np.isfinite(full).all():
                raise ValueError("Fold-local gaze transformation produced nonfinite values")
            raw0, pred0 = ridge_predictions(base[train], base[test], outcomes[train], cfg["ridge_penalty"], bounds)
            raw1, pred1 = ridge_predictions(full[train], full[test], outcomes[train], cfg["ridge_penalty"], bounds)
            frames.append(rows.loc[test, [key, "person_alias", *context, outcome, "repeat", "fold"]]
                          .assign(train_people=len(train_people), baseline=pred0, with_gaze=pred1,
                                  baseline_clipped=raw0 != pred0, with_gaze_clipped=raw1 != pred1))
    prediction = pd.concat(frames, ignore_index=True)
    if (not prediction.groupby(key).size().eq(len(cfg["seeds"])).all()
            or prediction[key].nunique() != len(data)
            or prediction.duplicated(["repeat", key]).any()):
        raise ValueError("Incomplete held-out episode coverage")
    return prediction


def losses(pred, cfg, family_size, outcome, ceiling=None):
    p = pred.copy()
    p["base_abs"] = (p.baseline - p[outcome]).abs()
    p["gaze_abs"] = (p.with_gaze - p[outcome]).abs()
    p["base_sq"] = p.base_abs ** 2
    p["gaze_sq"] = p.gaze_abs ** 2
    per_person = p.groupby("person_alias")[["base_abs", "gaze_abs", "base_sq", "gaze_sq"]].mean()
    gain = (per_person.base_abs - per_person.gaze_abs).to_numpy()
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    draws = gain[rng.integers(len(gain), size=(cfg["bootstrap_draws"], len(gain)))].mean(axis=1)
    bound = .025 / family_size
    lo, hi = np.quantile(draws, [.025, .975])
    family_lo, family_hi = np.quantile(draws, [bound, 1 - bound])
    repeats = p.groupby(["repeat", "person_alias"])[["base_abs", "gaze_abs"]].mean().reset_index()
    repeat_gain = (repeats.base_abs - repeats.gaze_abs).groupby(repeats.repeat).mean()
    observed_ceiling = p[p[outcome].eq(ceiling)]
    return dict(baseline_mae=per_person.base_abs.mean(), gaze_mae=per_person.gaze_abs.mean(),
                mae_gain=gain.mean(), lower_95=lo, upper_95=hi,
                family_lower_95=family_lo, family_upper_95=family_hi,
                baseline_rmse=np.sqrt(per_person.base_sq.mean()), gaze_rmse=np.sqrt(per_person.gaze_sq.mean()),
                min_repeat_gain=repeat_gain.min(), max_repeat_gain=repeat_gain.max(),
                repeats_positive=int(repeat_gain.gt(0).sum()),
                baseline_ceiling_mae=observed_ceiling.base_abs.mean(),
                gaze_ceiling_mae=observed_ceiling.gaze_abs.mean(),
                baseline_clipped=int(p.baseline_clipped.sum()), gaze_clipped=int(p.with_gaze_clipped.sum())), repeat_gain
