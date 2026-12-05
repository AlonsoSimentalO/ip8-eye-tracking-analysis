"""Rebecca JRD quality audit and participant-clustered association models."""

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from ip8.analysis.event_gate_report import records
from ip8.analysis.preparation import write_table
from ip8.io.tables import load_json, write_json
from ip8.models.statistical.association import cluster_ols, collinearity, estimates, influence
from ip8.provenance.store import sha256
from ip8.provenance.store import sealed_file as sealed
from ip8.visualization.phase4 import setup


FEATURES = ("rms_spatial_dispersion", "normalized_grid_entropy")
QUALITY = ("overall_support_fraction", "minimum_bin_support_fraction", "longest_unsupported_seconds")
CONTEXT = ["segment_id", "study_alias", "condition_code", "route_number", "block_number"]


def save_table(out, name, frame):
    write_table(out / name, records(frame))


def audit(root, out, cfg):
    path, digest = sealed(root / cfg["prepared"], "route_features.parquet")
    # Read only exposure, feature and coverage fields in the pre-model audit.
    frame = pd.read_parquet(path, columns=CONTEXT + ["policy", "eligible", *FEATURES, *QUALITY])
    views = [frame[frame.policy.eq(policy)].drop(columns="policy") for policy in ("Strict", "Flexible")]
    pair = views[0].merge(views[1], on=CONTEXT, validate="one_to_one", suffixes=("_strict", "_flexible"))
    if len(pair) != 236 or len(frame) != 472:
        raise ValueError("Expected a one-to-one policy comparison of all 236 learning episodes")
    pair["membership"] = np.select(
        [pair.eligible_strict & pair.eligible_flexible, pair.eligible_flexible, pair.eligible_strict],
        ["both", "flexible_only", "strict_only"], default="neither",
    )
    coverage = []
    for label in ("all", "condition_code", "route_number", "block_number"):
        cells = [("all", pair)] if label == "all" else pair.groupby(label)
        for value, cell in cells:
            strict, flex = (cell[cell[f"eligible_{p}"]] for p in ("strict", "flexible"))
            coverage.append({
                "group": label, "level": str(value), "linked": len(cell), "strict_n": len(strict),
                "flexible_n": len(flex), "both_n": int(cell.membership.eq("both").sum()),
                "strict_people": strict.study_alias.nunique(), "flexible_people": flex.study_alias.nunique(),
                "flexible_only_people": len(set(flex.study_alias) - set(strict.study_alias)),
            })
    deltas, composition = [], []
    for name, group in pair.groupby("membership"):
        for metric in (*FEATURES, *QUALITY):
            strict = group[f"{metric}_strict"]
            flex = group[f"{metric}_flexible"]
            delta = (flex - strict).dropna()
            deltas.append({"membership": name, "metric": metric, "paired_values": len(delta),
                           "median_signed_delta": delta.median(), "median_abs_delta": delta.abs().median(),
                           "p95_abs_delta": delta.abs().quantile(.95), "max_abs_delta": delta.abs().max(),
                           "strict_iqr": strict.quantile(.75) - strict.quantile(.25)})
            composition.append({"membership": name, "metric": metric, "episodes": len(group),
                                "strict_median": strict.median(), "flexible_median": flex.median()})
    for name, value in {"paired_policy": pair, "coverage": pd.DataFrame(coverage),
                        "paired_measurement_deltas": pd.DataFrame(deltas),
                        "quality_composition": pd.DataFrame(composition)}.items():
        save_table(out, name, value)
    write_json(out / "source.json", {"path": path.relative_to(root).as_posix(), "sha256": digest,
                                     "outcome_columns_read": False})
    return {"paired": len(pair), "membership": pair.membership.value_counts().to_dict()}


def design(data):
    x = pd.DataFrame({"Intercept": np.ones(len(data)),
                      "condition_B": data.condition_code.eq("B").astype(float),
                      "support_per_10pp": (data.overall_support_fraction - .9) / .1}, index=data.index)
    for name in ("route_number", "block_number"):
        for level in (2, 3, 4):
            x[f"{name}_{level}"] = data[name].eq(level).astype(float)
    return x


def describe_outcome(data, label):
    y = data.jrd_mean_deg
    return {"cohort": label, "episodes": len(y), "people": data.study_alias.nunique(),
            "minimum_deg": y.min(), "maximum_deg": y.max(), "mean_deg": y.mean(),
            "sd_deg": y.std(ddof=1), "median_deg": y.median(), "skewness": stats.skew(y, bias=False),
            "distinct_route_means": int(y.nunique()), "mean_at_0_or_180": int(y.isin([0, 180]).sum()),
            "people_with_repeats": int(data.groupby("study_alias").size().gt(1).sum())}


def evaluate(sample, label, cfg):
    data = sample.sort_values(["study_alias", "route_number"]).reset_index(drop=True)
    groups = data.study_alias.to_numpy()
    y = data.jrd_mean_deg.to_numpy(float)
    base = design(data)
    meta = {"cohort": label, "episodes": len(data), "people": len(np.unique(groups)),
            "A_episodes": int(data.condition_code.eq("A").sum()), "B_episodes": int(data.condition_code.eq("B").sum()),
            "A_people": data.loc[data.condition_code.eq("A"), "study_alias"].nunique(),
            "B_people": data.loc[data.condition_code.eq("B"), "study_alias"].nunique()}
    if not np.isfinite(y).all() or not np.isfinite(base.to_numpy()).all():
        raise ValueError("Invalid baseline model inputs")
    table = {k: [] for k in ["effects", "coefficients", "fit_diagnostics", "vif", "residuals", "influence"]}
    for feature in ("baseline", *cfg["feature_steps"]):
        model = base.copy()
        step = cfg["feature_steps"].get(feature)
        if step:
            model["gaze"] = (data[feature] - data[feature].mean()) / step
        x = model.to_numpy()
        n, p = x.shape
        names = list(model.columns)
        rank = np.linalg.matrix_rank(x)
        if rank != p or not np.isfinite(x).all() or meta["people"] <= p + 4:
            raise ValueError(f"Unsupported design: {label}/{feature}")
        fit = cluster_ols(x, y, groups)
        if not fit["valid_covariance"]:
            raise ValueError(f"Invalid covariance: {label}/{feature}")
        tag = {**meta, "feature": feature}
        terms = estimates(fit, names)
        table["coefficients"].extend({**tag, **term} for term in terms)
        if step:
            result = terms[-1]
            p_value = 2 * stats.t.sf(abs(result["estimate"] / result["standard_error"]), meta["people"] - 1)
            table["effects"].append({**tag, "step": step, **result, "p_value": p_value})
        table["vif"].extend({**tag, **r} for r in collinearity(x, names))
        residual = fit["residual"]
        fitted = fit["marginal"]
        hat = np.sum(np.linalg.qr(x, mode="reduced")[0] ** 2, axis=1)
        sd = np.sqrt(fit["residual_variance"])
        z = residual / (sd * np.sqrt(1 - hat))
        # Correlation of residuals across all within-person route pairs, descriptive only.
        pairs = []
        for group in np.unique(groups):
            values = residual[groups == group]
            i, j = np.triu_indices(len(values), 1)
            pairs.extend(zip(values[i], values[j]))
        pair = np.asarray(pairs)
        symmetric = np.vstack([pair, pair[:, ::-1]])
        table["fit_diagnostics"].append({
            **tag, "design_rank": rank, "design_columns": p, "design_condition": np.linalg.cond(x),
            "standardized_residual_max_abs": np.max(abs(z)), "residual_skewness": stats.skew(residual, bias=False),
            "residual_sd_deg": sd, "within_person_residual_pair_correlation": np.corrcoef(symmetric.T)[0, 1],
            "fitted_min_deg": fitted.min(), "fitted_max_deg": fitted.max(),
            "fitted_outside_0_180": int(((fitted < 0) | (fitted > 180)).sum()),
            "max_row_leverage": hat.max(), "rows_above_2p_over_n": int((hat > 2 * p / n).sum()),
            "in_sample_r2": 1 - np.sum(residual ** 2) / np.sum((y - y.mean()) ** 2),
        })
        table["residuals"].extend(data[CONTEXT + ["jrd_mean_deg"]].assign(
            cohort=label, feature=feature, fitted_deg=fitted, residual_deg=residual, standardized_residual=z,
            leverage=hat).to_dict("records"))
        if step:
            table["influence"].extend({**tag, **r} for r in influence(fit, x, y, groups, names)
                                      if r["term"] in {"gaze", "ALL"})
    return table


def figures(out, effects, residuals, features=FEATURES,
            labels=("Global RMS (+0.05)", "Normalized Grid Entropy (+0.10)")):
    plt, save = setup(out)
    fig, axes = plt.subplots(1, len(features), sharey=True, figsize=(5 * len(features), 3.8))
    axes = np.atleast_1d(axes)
    cohorts = ["Strict primary", "Flexible sensitivity", "Strict recognition restriction"]
    for ax, feature, title in zip(axes, features, labels):
        cells = effects[effects.feature.eq(feature)].set_index("cohort").reindex(cohorts).dropna(subset=["estimate"])
        ax.errorbar(cells.estimate.to_numpy(), [cohorts.index(label) for label in cells.index],
                    xerr=np.vstack([cells.estimate - cells.lower_95, cells.upper_95 - cells.estimate]),
                    fmt="o", color="#32658a", capsize=3)
        ax.axvline(0, lw=.8, color="#888888")
        ax.set(title=title, xlabel="Adjusted JRD error difference (degrees)", yticks=range(len(cohorts)),
               yticklabels=cohorts)
    axes[0].invert_yaxis()
    save(fig, "01_association_effects")

    fig, axes = plt.subplots(len(features), 2, figsize=(10, 3.5 * len(features)), squeeze=False)
    for ax, feature, title in zip(axes, features, labels):
        data = residuals[residuals.cohort.eq("Strict primary") & residuals.feature.eq(feature)]
        for condition, shade in [("A", "#32658a"), ("B", "#ad5e35")]:
            group = data[data.condition_code.eq(condition)]
            ax[0].scatter(group.fitted_deg, group.residual_deg, s=14, alpha=.65, color=shade, label=condition)
        ax[0].axhline(0, lw=.8, color="#888888")
        ax[0].legend(title="Condition")
        ax[0].set(title=title, xlabel="Fitted JRD error (degrees)", ylabel="Residual (degrees)")
        (expected, observed), (slope, intercept, _) = stats.probplot(data.standardized_residual)
        ax[1].scatter(expected, observed, s=12, color="#32658a")
        ax[1].plot(expected, intercept + slope * expected, lw=.9, color="#888888")
        ax[1].set(xlabel="Theoretical normal quantiles", ylabel="Standardized residual quantiles")
    save(fig, "02_primary_residual_diagnostics")


def run(root, out, cfg):
    source, digest = sealed(root / cfg["prepared"], "route_features.parquet")
    audit_path, audit_digest = sealed(root / cfg["audit"], "source.json")
    decision = root / cfg["quality_decision"]
    audit_input = load_json(audit_path)
    if audit_input["outcome_columns_read"] or audit_input["sha256"] != digest or not decision.is_file():
        raise ValueError("Verified outcome-blind audit and written quality decision required")
    sources = {path.relative_to(root).as_posix(): value for path, value in
               ((source, digest), (audit_path, audit_digest), (decision, sha256(decision)))}
    data = pd.read_parquet(source)
    strict = data[data.policy.eq("Strict") & data.eligible]
    flexible = data[data.policy.eq("Flexible") & data.eligible]
    recognition = strict[strict.recognition_hr_gt_half]
    if (len(data) != 472 or data.duplicated(["segment_id", "policy"]).any()
            or not set(strict.segment_id) <= set(flexible.segment_id)
            or (len(strict), len(flexible), len(recognition)) != (195, 207, 133)):
        raise ValueError("Frozen eligible episode inventory changed")
    cohorts = {"Strict primary": strict, "Flexible sensitivity": flexible,
               "Strict recognition restriction": recognition}
    tables = {}
    for label, sample in cohorts.items():
        for name, results in evaluate(sample, label, cfg).items():
            tables.setdefault(name, []).extend(results)
    tables = {name: pd.DataFrame(rows) for name, rows in tables.items()}
    effects = tables["effects"]
    primary = effects.cohort.eq("Strict primary")
    effects.loc[primary, "p_holm"] = multipletests(effects.loc[primary, "p_value"], method="holm")[1]
    tables["outcome_distribution"] = pd.DataFrame([
        describe_outcome(sample, label) for label, sample in {
            "All gaze-linked": data[data.policy.eq("Strict")], **cohorts}.items()
    ])
    for name, value in tables.items():
        save_table(out, name, value)
    figures(out, effects, tables["residuals"])
    if any(sha256(root / path) != checksum for path, checksum in sources.items()):
        raise ValueError("Frozen input or pre-model decision changed")
    write_json(out / "sources.json", sources)
    return {"effects": len(effects), "primary_people": strict.study_alias.nunique(),
            "primary_episodes": len(strict), "fitted_models_including_baselines": len(tables["fit_diagnostics"])}
