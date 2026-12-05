"""Within-Ismini associations between learning gaze and subsequent recall."""

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from ip8.analysis.event_gate_report import records
from ip8.analysis.preparation import write_table
from ip8.analysis.rq3_prepare import KEY, OUTCOME, POLICIES
from ip8.io.tables import load_json, write_json
from ip8.models.statistical.association import cluster_ols
from ip8.models.statistical.recall import fraction_effect, fractional_logit, interval
from ip8.provenance.store import sha256
from ip8.visualization.phase4 import setup


ELIGIBILITY = {
    "rms_spatial_dispersion": "global_eligible",
    "normalized_grid_entropy": "global_eligible",
    "temporal_rms_change": "temporal_phase5_model_eligible",
    "mean_fixation_duration_ms": "fixation_phase5_model_eligible",
}
LABELS = {
    "rms_spatial_dispersion": "Global RMS (+0.05)",
    "normalized_grid_entropy": "Grid Entropy (+0.10)",
    "temporal_rms_change": "Temporal RMS Change (+0.02)",
    "mean_fixation_duration_ms": "Mean Fixation Duration (+25 ms)",
}


def design(data, specification, global_family):
    quality = data.overall_support_percent if global_family else 100 * data.local_coverage
    values = {
        "Intercept": np.ones(len(data)),
        "Older": data.age_group.eq("Older").astype(float),
        "Part2": data.phase.eq("Part2").astype(float),
        "Block_position": data.observed_block_position - 2,
        "Quality_10pp": (quality - 80) / 10,
    }
    if global_family:
        for stimulus in sorted(data.stimulus.unique())[1:]:
            values[f"Stimulus_{stimulus}"] = data.stimulus.eq(stimulus).astype(float)
    if specification == "ability":
        values["MRT_per10"] = (data.MRT40 - 20) / 10
        values["VSM_per10"] = (data.VSM24 - 12) / 10
    baseline = pd.DataFrame(values, index=data.index)
    if specification == "within_between":
        between = data.groupby("person_alias").gaze_scaled.transform("mean")
        terms = {"gaze_within": data.gaze_scaled - between, "gaze_between": between}
    else:
        terms = {"gaze": data.gaze_scaled}
    return baseline, baseline.assign(**terms), tuple(terms)


def describe_fit(y, prediction, raw_scale, p):
    residual = y - prediction
    return {
        "in_sample_mae": float(np.abs(residual).mean() * raw_scale),
        "in_sample_rmse": float(np.sqrt(np.mean(residual ** 2)) * raw_scale),
        "predicted_min": float(prediction.min() * raw_scale),
        "predicted_max": float(prediction.max() * raw_scale),
        "max_abs_residual": float(np.abs(residual).max() * raw_scale),
        "pearson_vs_binomial": float(np.sum((7 if raw_scale == 7 else 1)
                                             * residual ** 2 / (prediction * (1 - prediction)))
                                     / (len(y) - p)),
    }


def analyze(data, metadata, config):
    spec = metadata["specification"]
    global_family = metadata["family"] == "episode"
    y_raw = data[OUTCOME].to_numpy(float)
    groups = data.person_alias.to_numpy()
    people = data.person_alias.nunique()
    ceiling_n = int(sum(y_raw == 7))
    repeated = data.groupby("person_alias").size().gt(1).sum()
    result = {**metadata, "episodes": len(data), "people": people,
              "younger_people": data.loc[data.age_group.eq("Younger"), "person_alias"].nunique(),
              "older_people": data.loc[data.age_group.eq("Older"), "person_alias"].nunique(),
              "people_with_multiple_episodes": int(repeated),
              "ceiling_n": ceiling_n, "gaze_min": data.value.min(), "gaze_max": data.value.max(),
              "recall_mean": data[OUTCOME].mean(), "distinct_recall": data[OUTCOME].nunique()}
    if people < config["minimum_people"]:
        return [{**result, "status": "no_visible_exposure" if not len(data) and metadata["feature"] == "P1M:B4"
                 else "insufficient_people"}], []
    if spec == "ceiling" and min(ceiling_n, len(data) - ceiling_n) < config["minimum_ceiling_class"]:
        return [{**result, "status": "insufficient_ceiling_class"}], []
    step = metadata["feature_step"]
    model_data = data.assign(gaze_scaled=(data.value - data.value.mean()) / step)
    base, full, terms = design(model_data, spec, global_family)
    x0, x1 = base.to_numpy(float), full.to_numpy(float)
    if (not np.isfinite(x1).all() or np.linalg.matrix_rank(x1) != x1.shape[1]
            or people <= x1.shape[1] + 4 or len(np.unique(y_raw)) < 3):
        return [{**result, "status": "unsupported_design"}], []
    if spec == "identity":
        fit = cluster_ols(x1, y_raw, groups) if global_family else None
        if fit is None:
            raise ValueError("Identity sensitivity is defined for episode-level features")
        vector = np.zeros(x1.shape[1])
        vector[-1] = 1
        return [{**result, "status": "estimated", "term": "gaze",
                 **interval(float(fit["beta"][-1]), vector, fit["cov"], people - 1),
                 "predicted_min": float(min(fit["marginal"])),
                 "predicted_max": float(max(fit["marginal"]))}], []

    scale = 100 if spec == "ceiling" else 7
    y = (y_raw == 7).astype(float) if spec == "ceiling" else y_raw / 7
    try:
        checks0, f0 = fractional_logit(x0, y, groups, global_family)
        checks1, f1 = fractional_logit(x1, y, groups, global_family)
        result.update({f"baseline_{name}": value for name, value in checks0.items()})
        result.update(checks1)
        if f0 is None or f1 is None:
            return [{**result, "status": "unstable_fit"}], []
        result.update({f"baseline_{name}": value for name, value in describe_fit(y, f0[1], scale, x0.shape[1]).items()})
        result.update(describe_fit(y, f1[1], scale, x1.shape[1]))
        effects = [
            {**result, "status": "estimated", "term": term, "df": f1[3],
             **fraction_effect(x1, f1, full.columns.get_loc(term), scale)}
            for term in terms
        ]
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        return [{**result, "status": "fit_error", "warnings": str(error)}], []

    if spec not in {"primary", "ceiling"}:
        return effects, []
    diagnostic_data = data.assign(observed=y * scale, baseline=f0[1] * scale, fitted=f1[1] * scale)
    # Fixed stimulus-and-age cells retain case-mix information and observed ceiling.
    calibration = []
    for (stimulus, age), group in diagnostic_data.groupby(["stimulus", "age_group"]):
        calibration.append({
            **metadata, "stimulus": stimulus, "age_group": age, "episodes": len(group),
            "people": group.person_alias.nunique(), "observed_mean": group.observed.mean(),
            "baseline_mean": group.baseline.mean(), "fitted_mean": group.fitted.mean(),
            "observed_ceiling_fraction": group[OUTCOME].eq(7).mean(),
        })
    return effects, calibration


def analyses(eligible, family, feature, step, config):
    strict, flexible = (eligible[eligible.policy.eq(policy)] for policy in POLICIES)
    shared = set(strict[KEY]) & set(flexible[KEY])
    specifications = []
    for data, policy in [(strict, "Strict"), (flexible, "Flexible")]:
        for spec in ("primary", "common_policy", "ability", "ceiling"):
            cohort = data[data[KEY].isin(shared)] if spec == "common_policy" else data
            specifications.append((cohort, policy, spec))
        if family == "episode":
            specifications.extend([
                (data, policy, "within_between"),
                (data, policy, "identity"),
                (data[~data.condition.eq("R")], policy, "no_realistic"),
                (data[data.all_four_eligible], policy, "common_four"),
            ])
    results, diagnostics = [], []
    for sample, policy, spec in specifications:
        meta = {"policy": policy, "family": family, "feature": feature,
                "specification": spec, "feature_step": step,
                "effect_unit": "ceiling_probability_pp" if spec == "ceiling" else "recall_points"}
        effects, cells = analyze(sample, meta, config)
        results.extend(effects)
        diagnostics.extend(cells)
    return results, diagnostics


def adjust(frame):
    # Separate mean and ceiling multiplicity families. Sensitivities remain descriptive.
    designated = frame[frame.specification.isin(["primary", "ceiling"])]
    for _, index in designated.groupby(["policy", "family", "specification"]).groups.items():
        raw = frame.loc[index, "p_value"]
        for name, method in [("q_BH", "fdr_bh"), ("q_BY", "fdr_by")]:
            q = multipletests(raw.fillna(1), method=method)[1]
            frame.loc[index, name] = np.where(raw.notna(), q, np.nan)


def plots(out, results):
    plt, save = setup(out)
    primary = results[results.specification.eq("primary")]
    panels = {
        "01_episode_feature_effects": list(ELIGIBILITY),
        "02_P1M_aoi_effects": sorted(primary.loc[primary.feature.str.startswith("P1M:"), "feature"].unique()),
        "03_P2M_aoi_effects": sorted(primary.loc[primary.feature.str.startswith("P2M:"), "feature"].unique()),
    }
    for name, keys in panels.items():
        fig, ax = plt.subplots(figsize=(9, max(3, len(keys) * .40)))
        for policy, shift, color in [("Strict", -.14, "#32658a"), ("Flexible", .14, "#ad5e35")]:
            subset = primary[primary.policy.eq(policy)].set_index("feature").loc[keys]
            positions = np.arange(len(keys)) + shift
            ok = subset.effect.notna()
            shown = subset[ok]
            ax.errorbar(shown.effect, positions[ok],
                        xerr=[shown.effect - shown.lower_95, shown.upper_95 - shown.effect],
                        color=color, fmt="o", ms=4, capsize=2, label=policy)
            for position, row in zip(positions, subset.itertuples()):
                ax.text(1.01, position, f"{row.episodes}", transform=ax.get_yaxis_transform(),
                        va="center", color=color, fontsize=8)
        ax.set(yticks=np.arange(len(keys)), yticklabels=[LABELS.get(key, key) for key in keys],
               xlabel="Adjusted change in expected recall points (pointwise 95% CI)",
               title="Learning gaze and immediate turn recall")
        ax.axvline(0, lw=.8, color="#888888")
        if name != "01_episode_feature_effects":
            all_aoi = primary[~primary.family.eq("episode")]
            bound = 1.06 * max(abs(all_aoi.lower_95.min()), abs(all_aoi.upper_95.max()))
            ax.set_xlim(-bound, bound)
        ax.set_ylim(len(keys) - .55, -.55)
        ax.text(1.01, 1.01, "Episodes", transform=ax.transAxes, fontsize=8)
        ax.legend()
        save(fig, name)


def run(root, out, config):
    source = root / config["prepared"]
    manifest = load_json(source / "run.json")
    inputs = {}
    tables = []
    for name in ["learning_episodes.parquet", "aoi_dwell.parquet"]:
        path = source / name
        digest = sha256(path)
        if manifest["status"] != "complete" or manifest["outputs"].get(name) != digest:
            raise ValueError(f"Unverified Phase 1/2 input: {name}")
        inputs[path.relative_to(root).as_posix()] = digest
        tables.append(pd.read_parquet(path))
    episodes, aoi = tables
    if episodes.duplicated(["policy", KEY]).any() or aoi.duplicated(["policy", KEY, "aoi_id"]).any():
        raise ValueError("Nonunique analysis registries")
    episodes["all_four_eligible"] = episodes[list(set(ELIGIBILITY.values()))].all(axis=1)
    inventory = []
    for feature, flag in ELIGIBILITY.items():
        view = episodes[episodes[flag]].assign(value=episodes.loc[episodes[flag], feature])
        inventory.append((view, "episode", feature, config["feature_steps"][feature]))
    for feature, rows in aoi.groupby("aoi_id", sort=True):
        view = rows[rows.technical_base].assign(value=rows.loc[rows.technical_base, "dwell_fraction"])
        inventory.append((view, rows.family.iloc[0], feature, config["aoi_step"]))

    all_results, all_diagnostics = [], []
    for data, family, feature, step in inventory:
        effects, diagnostics = analyses(data, family, feature, step, config)
        all_results.extend(effects)
        all_diagnostics.extend(diagnostics)
    results = pd.DataFrame(all_results)
    adjust(results)
    primary = results[results.specification.eq("primary")]
    count = primary.groupby(["policy", "family"]).size()
    for policy in POLICIES:
        if count[policy].to_dict() != {"episode": 4, "object": 34, "union": 2}:
            raise ValueError(f"Incomplete primary inventory: {policy}")
    for name, frame in {
        "associations": results,
        "primary_associations": primary,
        "observed_fitted_cells": pd.DataFrame(all_diagnostics),
    }.items():
        write_table(out / name, records(frame))
    plots(out, results)
    for path, digest in inputs.items():
        if sha256(root / path) != digest:
            raise ValueError(f"Frozen input changed: {path}")
    write_json(out / "sources.json", inputs)
    return {"primary_rows": len(primary), "primary_estimates": int(primary.status.eq("estimated").sum()),
            "total_result_rows": len(results)}
