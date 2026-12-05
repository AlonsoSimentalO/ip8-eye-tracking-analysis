"""Prepare the Ismini RQ3 outcome and feature ledgers from sealed releases."""

import numpy as np
import pandas as pd

from ip8.analysis.event_gate_report import records
from ip8.analysis.preparation import write_table
from ip8.io.tables import load_json, write_json
from ip8.provenance.store import sha256
from ip8.visualization.phase4 import setup


KEY = "media_interval_id"
POLICIES = ("Strict", "Flexible")
IDENTITY = [KEY, "person_alias", "age_group", "stimulus", "phase"]
OUTCOME = "turn_recall"
GLOBAL = ["rms_spatial_dispersion", "normalized_grid_entropy"]
ADDITIONAL = {
    "temporal": ("temporal_rms_change", ["minimum_early_late_support_percent"]),
    "fixation": ("mean_fixation_duration_ms", ["complete_fixation_events", "censored_fraction"]),
}


def verify_rows(reference, linked, columns):
    left = reference.set_index(KEY)[columns].sort_index()
    right = linked.set_index(KEY)[columns].sort_index()
    pd.testing.assert_frame_equal(left, right, check_dtype=False)


def coverage(frame, groups):
    rows = []
    for labels, group in frame.groupby(groups, sort=True):
        eligible = group[group.feature_eligible]
        excluded = group[~group.feature_eligible]
        rows.append(dict(zip(groups, labels)) | {
            "captured": len(group),
            "eligible": len(eligible),
            "eligible_people": eligible.person_alias.nunique(),
            "eligible_recall_mean": eligible[OUTCOME].mean(),
            "ineligible_recall_mean": excluded[OUTCOME].mean(),
            "eligible_ceiling": int(eligible[OUTCOME].eq(7).sum()),
            "eligible_distinct_scores": eligible[OUTCOME].nunique(),
        })
    return pd.DataFrame(rows)


def run(root, out, config):
    sources = {}

    def read(release, relative, columns=None):
        folder = root / config[release]
        path = folder / relative
        seal = load_json(folder / "run.json")
        digest = sha256(path)
        if seal["status"] != "complete" or seal["outputs"].get(relative) != digest:
            raise ValueError(f"Input failed manifest verification: {path}")
        sources[path.relative_to(root).as_posix()] = digest
        return pd.read_parquet(path, columns=columns)

    linkage = read("recall", "A_sources/score_linkage.parquet")
    if (len(linkage) != 486 or linkage.duplicated(["person_alias", "stimulus"]).any()
            or not linkage[OUTCOME].isin(range(8)).all()):
        raise ValueError("Unexpected source recall registry")
    outcome = linkage.dropna(subset=[KEY])
    if len(outcome) != 483 or not outcome[KEY].is_unique or outcome.person_alias.nunique() != 81:
        raise ValueError("Unexpected gaze-linked recall inventory")

    aoi = read("aoi", "episode_support.parquet")
    if aoi.duplicated(["policy", KEY, "aoi_id"]).any() or not aoi[["shift_us", "dx_px", "dy_px"]].eq(0).all().all():
        raise ValueError("Expected unique nominal AOI rows")
    episodes, aoi_ledgers, feature_ledgers = [], [], []
    context = ["policy", KEY, "person_alias", "age_group", "stimulus", "condition", OUTCOME]
    for policy in POLICIES:
        rel = f"{policy}/episode_registry.parquet"
        covariates = ["recording_id", "route", "condition", "start_us", "stop_us",
                      "observed_block_position", "MRT40", "VSM24", "exact_age_years", "Gender"]
        quality = ["overall_support_percent", "minimum_bin_support_percent", "longest_unsupported_seconds"]
        episode = read("recall", rel, IDENTITY + covariates + quality + GLOBAL +
                       [OUTCOME, "eligible", "eligibility_reason"])
        verify_rows(outcome, episode, IDENTITY[1:] + covariates[:5] + [OUTCOME])
        episode = episode.rename(columns={"eligible": "global_eligible", "eligibility_reason": "global_reason"})
        episode["policy"] = policy
        episode["aoi_in_scope"] = episode.stimulus.isin(["P1M", "P2M"])
        options = [(name, "global_eligible", "global_reason") for name in GLOBAL]
        for release, (feature, diagnostics) in ADDITIONAL.items():
            columns = [feature, "eligible", "eligibility_reason", "phase5_model_eligible", "phase5_reason", *diagnostics]
            sidecar = read(release, rel, IDENTITY + columns)
            verify_rows(episode, sidecar, IDENTITY[1:])
            rename = {name: f"{release}_{name}" for name in columns[1:5]}
            episode = episode.merge(sidecar[[KEY, *columns]].rename(columns=rename), on=KEY, validate="one_to_one")
            options.append((feature, rename["phase5_model_eligible"], rename["phase5_reason"]))
        episodes.append(episode)
        for name, eligible, reason in options:
            view = episode[context].assign(feature=name, feature_eligible=episode[eligible],
                                           eligibility_reason=episode[reason], value=episode[name])
            feature_ledgers.append(view)

        local = aoi[aoi.policy.eq(policy)].copy()
        scoped = episode[episode.aoi_in_scope]
        if set(local[KEY]) != set(scoped[KEY]) or len(scoped) != 161:
            raise ValueError("AOI inventory differs from the Mixed learning registry")
        check = [*IDENTITY[1:], OUTCOME, "MRT40", "VSM24", "observed_block_position"]
        verify_rows(scoped, local[[KEY, *check]].drop_duplicates(), check)
        local = local.merge(scoped[[KEY, "condition", "overall_support_percent", "global_eligible"]],
                            on=KEY, validate="many_to_one")
        expected = (local.visible_seconds.ge(1) & local.observed_visible_seconds.ge(1)
                    & local.local_coverage.ge(.5))
        if not expected.eq(local.technical_base).all():
            raise ValueError("AOI quality flags failed reconciliation")
        local["eligibility_reason"] = np.select(
            [local.technical_base, local.visible_seconds.eq(0), local.observed_visible_seconds.eq(0),
             local.visible_seconds.lt(1) | local.observed_visible_seconds.lt(1)],
            ["eligible", "invisible", "unobserved", "less_than_one_second"],
            default="local_coverage_below_50pct",
        )
        aoi_ledgers.append(local)
        feature_ledgers.append(local[context + ["aoi_id", "technical_base", "eligibility_reason", "dwell_fraction"]]
                               .rename(columns={"aoi_id": "feature", "technical_base": "feature_eligible",
                                                "dwell_fraction": "value"}))

    episode = pd.concat(episodes, ignore_index=True)
    local = pd.concat(aoi_ledgers, ignore_index=True)
    features = pd.concat(feature_ledgers, ignore_index=True)
    region_counts = {"P1M": 19, "P2M": 17}
    observed_regions = local.groupby(["policy", "stimulus", KEY]).aoi_id.nunique()
    expected_regions = observed_regions.index.get_level_values("stimulus").map(region_counts)
    if (len(episode) != 966 or not observed_regions.eq(expected_regions).all()
            or len(features) != 966 * 4 + len(local)):
        raise ValueError("Incomplete metric ledgers")
    if not np.isfinite(features.loc[features.feature_eligible, "value"]).all():
        raise ValueError("An eligible metric has an undefined value")
    by_feature = coverage(features, ["policy", "feature"])
    tables = {
        "outcome_registry": linkage.drop(columns=["native_participant_id", "candidate_code"]),
        "learning_episodes": episode,
        "aoi_dwell": local,
        "feature_coverage": by_feature,
        "coverage_by_age_stimulus": coverage(features, ["policy", "feature", "age_group", "stimulus"]),
        "coverage_by_recall": coverage(features, ["policy", "feature", OUTCOME]),
        "coverage_by_age_stimulus_recall": coverage(features, ["policy", "feature", "age_group", "stimulus", OUTCOME]),
        "eligibility_counts": features.groupby(["policy", "feature", "eligibility_reason"], dropna=False)
        .size().rename("episodes").reset_index(),
    }
    for name, frame in tables.items():
        write_table(out / name, records(frame))
        pd.testing.assert_frame_equal(
            pd.read_parquet(out / f"{name}.parquet"), frame.reset_index(drop=True), check_dtype=False
        )
    plot_coverage(out, by_feature, tables["coverage_by_recall"])
    for path, digest in sources.items():
        if sha256(root / path) != digest:
            raise ValueError(f"Frozen input changed during preparation: {path}")
    write_json(out / "sources.json", sources)
    return {"linked_episodes": len(outcome), "participants": outcome.person_alias.nunique(),
            "source_only_scores": len(linkage) - len(outcome), "aoi_rows": len(local)}


def plot_coverage(out, by_feature, by_recall):
    plt, save = setup(out)
    aoi = by_feature[by_feature.feature.str.contains(":")]
    grid = aoi.pivot(index="feature", columns="policy", values="eligible").reindex(columns=POLICIES)
    fig, ax = plt.subplots(figsize=(6, 11))
    for idx, (policy, color) in enumerate(zip(POLICIES, ("#346890", "#b85f3c"))):
        ax.barh(np.arange(len(grid)) + idx * .38, grid[policy], height=.36, color=color, label=policy)
    ax.set(yticks=np.arange(len(grid)) + .19, yticklabels=grid.index,
           xlabel="Quality-eligible learning episodes", title="AOI dwell coverage by Mixed stimulus")
    ax.invert_yaxis()
    ax.legend()
    save(fig, "01_aoi_coverage")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, policy in zip(axes, POLICIES):
        panel = by_recall[by_recall.policy.eq(policy) & by_recall.feature.eq(GLOBAL[0])]
        ax.bar(panel[OUTCOME], panel.captured, color="#c5d1d9", label="Linked")
        ax.bar(panel[OUTCOME], panel.eligible, color="#346890", label="Global eligible")
        ax.set(title=policy, xlabel="Immediate turn recall (0–7)", xticks=range(8))
    axes[0].set_ylabel("Learning episodes")
    axes[0].legend()
    save(fig, "02_recall_coverage")
