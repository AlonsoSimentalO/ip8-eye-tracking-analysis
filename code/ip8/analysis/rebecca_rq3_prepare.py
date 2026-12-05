"""Verify Rebecca learning-to-JRD linkage and prepare spatial gaze features."""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ip8.analysis.event_gate_report import records
from ip8.analysis.preparation import write_table
from ip8.features.spatial import fuse, spatial_values, support_weights, temporal_support
from ip8.io.tables import load_json, write_json
from ip8.provenance.store import sha256
from ip8.studies import Study
from ip8.visualization.phase4 import setup


PERSON = ["study_alias", "eve_session_id", "condition_code"]
BLOCK = [*PERSON, "block_number", "route_number"]
TRIAL = ["study_alias", "eve_session_id", "sensor_data_id"]
FIELDS = ["recording_time_us", "validity_left", "validity_right",
          "gaze_left_x_mm", "gaze_left_y_mm", "gaze_right_x_mm", "gaze_right_y_mm"]


def link(read):
    scenes = read("structure", "scene_intervals.parquet")
    video = scenes[scenes.activity_kind.eq("route_video")][BLOCK + [
        "scene_interval_id", "recording_alias", "start_local_wall_us", "stop_local_wall_us"]]
    task = scenes[scenes.activity_kind.eq("JRD")][BLOCK + [
        "scene_interval_id", "start_local_wall_us", "stop_local_wall_us"]]
    route = video.merge(task, on=BLOCK, validate="one_to_one", suffixes=("_learning", "_jrd"))
    executed = read("structure", "executed_route_linkage.csv").rename(columns={"actual_task_route": "route_number"})
    route = route.merge(executed, on=["study_alias", "eve_session_id", "block_number", "route_number"],
                        validate="one_to_one")
    people = read("structure", "participants.csv")[PERSON + [
        "age_years", "sex_label", "sbsod_high_ability_mean", "has_gaze", "recording_alias"]]
    sessions = read("structure", "eve_sessions.csv")
    sessions = sessions[sessions.event_bearing][PERSON]
    if len(sessions) != 60:
        raise ValueError("Unexpected populated EVE session inventory")
    people = people.merge(sessions, on=PERSON, validate="one_to_one")
    route = route.merge(people, on=PERSON, validate="many_to_one", suffixes=("", "_person"))
    if (len(route) != 240 or not route.matches_configuration.all()
            or not route.groupby("study_alias").route_number.nunique().eq(4).all()
            or not route.recording_alias.fillna("").eq(route.recording_alias_person.fillna("")).all()
            or not route.stop_local_wall_us_learning.le(route.start_local_wall_us_jrd).all()):
        raise ValueError("Route order, identity or learning-to-JRD timing failed")

    trial = read("structure", "behavioural_trials.parquet").query("task == 'JRD'")
    markers = read("structure", "behaviour_gaze_linkage.parquet").query("task == 'JRD'")
    cols = TRIAL + ["scene_interval_id", "scene_match_count", "route_matches_scene",
                    "in_recording_duration", "response_relative_us", "first_sample_at_or_after_log_index"]
    trial = trial.merge(markers[cols], on=TRIAL, validate="one_to_one")
    trial = trial.merge(route[BLOCK + ["scene_interval_id_learning", "scene_interval_id_jrd",
                                      "stop_local_wall_us_learning", "start_local_wall_us_jrd",
                                      "stop_local_wall_us_jrd", "has_gaze", "recording_alias"]],
                        left_on=PERSON + ["route_number", "scene_interval_id"],
                        right_on=PERSON + ["route_number", "scene_interval_id_jrd"], validate="many_to_one",
                        suffixes=("", "_route"))
    circular = np.abs((trial.answer_angle_deg - trial.correct_angle_deg + 180) % 360 - 180)
    if (len(trial) != 1920 or not trial.groupby(BLOCK).size().eq(8).all()
            or not trial.scene_match_count.eq(1).all() or not trial.route_matches_scene.all()
            or not trial.recording_alias.fillna("").eq(trial.recording_alias_route.fillna("")).all()
            or not trial.in_recording_duration.eq(trial.has_gaze).all()
            or not trial.response_local_wall_us.ge(trial.start_local_wall_us_jrd).all()
            or not trial.response_local_wall_us.lt(trial.stop_local_wall_us_jrd).all()
            or not circular.eq(trial.angular_error_deg).all()
            or not circular.isin([0, 45, 90, 135, 180]).all()):
        raise ValueError("JRD correspondence, completeness or circular error failed")
    aggregates = trial.groupby(BLOCK).angular_error_deg.agg(jrd_trials="size", jrd_mean_deg="mean").reset_index()
    route = route.merge(aggregates, on=BLOCK, validate="one_to_one")
    benchmark = read("quality", "behaviour_person_route.csv")
    route = route.merge(benchmark[["study_alias", "route_number", "condition_code", "jrd_angular_error_mean_deg",
                                   "original_trials", "original_correct"]],
                        on=["study_alias", "route_number", "condition_code"], validate="one_to_one")
    np.testing.assert_allclose(route.jrd_mean_deg, route.jrd_angular_error_mean_deg, atol=1e-12, rtol=0)
    route["recognition_hr_gt_half"] = route.original_correct * 2 > route.original_trials

    segments = read("structure", "activity_intervals.parquet").query("activity_kind == 'route_video'")
    seg_cols = ["scene_interval_id_learning", "segment_id", "recording_key", "start_us", "stop_us",
                "sample_start_index", "sample_stop_index_exclusive", "samples"]
    segments = segments.rename(columns={"scene_interval_id": "scene_interval_id_learning"})
    route = route.merge(segments[BLOCK + ["recording_alias"] + seg_cols],
                        on=BLOCK + ["recording_alias", "scene_interval_id_learning"],
                        how="left", validate="one_to_one", indicator=True)
    if len(segments) != 236 or not route._merge.eq("both").eq(route.has_gaze).all():
        raise ValueError("Learning segment coverage failed")
    return route.drop(columns=["_merge", "recording_alias_person"]), trial


def pilot_check(data, xy, on_screen, weights, interval, values):
    start, stop, n_bins = interval
    if not on_screen.any():
        if any(value is not None for value in values.values()):
            raise ValueError("Empty pilot support has features")
        return
    points, dwell = xy[on_screen], weights[on_screen]
    center = (points * dwell[:, None]).sum(axis=0) / dwell.sum()
    rms = np.sqrt(sum(dwell * ((points - center) ** 2).sum(axis=1)) / dwell.sum())
    labels = np.minimum(np.floor(points * 4).astype(int), 3)
    counts = np.zeros((4, 4))
    np.add.at(counts, (labels[:, 0], labels[:, 1]), dwell)
    p = counts[counts > 0] / counts.sum()
    np.testing.assert_allclose([rms, -sum(p * np.log2(p)) / 4], list(values.values()), atol=1e-12, rtol=0)
    # Independent bin accounting by cumulative intersections up to each boundary.
    starts = data["recording_time_us"][on_screen]
    cumulative = [np.clip(edge - starts, 0, dwell).sum() for edge in np.linspace(start, stop, n_bins + 1)]
    bins = np.diff(cumulative) / ((stop - start) / n_bins)
    return bins


def extract(study, cohort, quality, cfg, track, pilot=False):
    recordings = {r.alias: r for r in study.recordings()}
    out = []
    for alias, routes in cohort.groupby("recording_alias"):
        record = recordings[alias]
        digest = track(record.parquet)
        if digest != record.metadata["output_sha256"]:
            raise ValueError(f"Recovered recording hash mismatch: {alias}")
        table = pq.ParquetFile(record.parquet, page_checksum_verification=True).read(columns=FIELDS)
        if table.num_rows != record.samples or any(col.null_count for col in table.columns):
            raise ValueError(f"Unexpected recovered sample count or nulls: {alias}")
        full = {name: table[name].combine_chunks().to_numpy() for name in FIELDS}
        clock = full["recording_time_us"]
        if (np.diff(clock) <= 0).any():
            raise ValueError("Nonmonotonic recording clock")
        for row in routes.itertuples():
            start, stop = int(row.start_us), int(row.stop_us)
            lo, hi = np.searchsorted(clock, [start, stop], side="left")
            if (lo, hi, hi - lo) != (row.sample_start_index, row.sample_stop_index_exclusive, row.samples):
                raise ValueError("Route interval indices differ from native clock")
            if f"RE:{record.recording_id}" != row.recording_key:
                raise ValueError("Route recording key mismatch")
            data = {k: v[lo:hi] for k, v in full.items()}
            times = data["recording_time_us"]
            weights, period = support_weights(times, start, stop, cfg["gap_limit_us"])
            for policy, rule in cfg["policies"].items():
                xy, valid, on_screen, _, any_eye_screen = fuse(data, record.geometry, rule["max_validity"])
                old = quality.loc[row.segment_id]
                if (policy == "Strict" and (valid.sum(), any_eye_screen.sum(), len(times))
                        != (old.any_code0, old.any_on_display, old.samples)):
                    raise ValueError(f"Phase F quality reconciliation failed: {row.segment_id}")
                if policy == "Flexible" and valid.sum() != old.sensitivity_code01:
                    raise ValueError("Phase F 0+1 sample count mismatch")
                measures = spatial_values(xy, on_screen, weights, grid=cfg["grid_size"])
                overall = weights[on_screen].sum() / (stop - start)
                bins, longest = temporal_support(times, weights, on_screen, start, stop, cfg["temporal_bins"])
                if pilot:
                    expected = pilot_check(data, xy, on_screen, weights,
                                           (start, stop, cfg["temporal_bins"]), measures)
                    if expected is not None:
                        np.testing.assert_allclose(bins, expected, atol=1e-10, rtol=0)
                eligible = overall >= rule["overall"] and min(bins) >= rule["each_bin"]
                out.append({"segment_id": row.segment_id, "policy": policy, "samples_reconciled": hi-lo,
                            "median_period_us": period, "finite_valid_samples": int(valid.sum()),
                            "fused_on_screen_samples": int(on_screen.sum()),
                            "overall_support_fraction": overall, "minimum_bin_support_fraction": min(bins),
                            "longest_unsupported_seconds": longest, "eligible": eligible,
                            "eligibility_reason": "eligible" if eligible else
                            "low_overall_support" if overall < rule["overall"] else "low_bin_support",
                            **{f"bin_{i}_support_fraction": value for i, value in enumerate(bins, 1)}, **measures})
    return pd.DataFrame(out)


def summaries(frame):
    rows = []
    for column in ("condition_code", "route_number", "block_number"):
        for (policy, label), cell in frame.groupby(["policy", column]):
            eligible = cell[cell.eligible]
            rows.append({"policy": policy, "group": column, "level": str(int(label)) if column != "condition_code" else label,
                         "linked_episodes": len(cell), "eligible_episodes": len(eligible),
                         "eligible_people": eligible.study_alias.nunique(),
                         "mean_jrd_eligible": eligible.jrd_mean_deg.mean(),
                         "mean_jrd_ineligible": cell.loc[~cell.eligible, "jrd_mean_deg"].mean()})
    return pd.DataFrame(rows)


def figures(out, linked, features):
    plt, save = setup(out)
    fig, ax = plt.subplots(figsize=(8, 4))
    edges = np.linspace(0, 180, 19)
    ax.hist(linked.jrd_mean_deg, bins=edges, histtype="step", lw=2, label="Linked (236)")
    for policy, data in features[features.eligible].groupby("policy", sort=False):
        ax.hist(data.jrd_mean_deg, bins=edges, histtype="step", lw=2, label=f"{policy} ({len(data)})")
    ax.set(xlabel="Mean JRD angular error by route (degrees)", ylabel="Episodes")
    ax.legend()
    save(fig, "01_jrd_coverage")

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9, 4))
    for ax, (policy, data) in zip(axes, features.groupby("policy", sort=False)):
        for condition, color, shift in [("A", "#32658a", -.17), ("B", "#ad5e35", .17)]:
            by_route = data[data.condition_code.eq(condition)].groupby("route_number").eligible.mean()
            ax.bar(by_route.index + shift, by_route * 100, width=.32, color=color, label=condition)
        ax.set(title=policy, xlabel="Physical route", xticks=[1, 2, 3, 4], ylim=(0, 105))
        ax.legend(title="Source condition")
    axes[0].set_ylabel("Eligible learning episodes (%)")
    save(fig, "02_eligibility_by_route")


def run(root, out, cfg):
    study = Study(root, "rebecca")
    inputs = {}
    releases = {"structure": study.base / "derived/experimental_structure/v1",
                "quality": study.base / "derived/quality_eda/v1"}

    def track(path):
        rel = path.relative_to(root).as_posix()
        if rel not in inputs:
            inputs[rel] = sha256(path)
        return inputs[rel]

    track(study.config_path)
    track(study.manifest_path)
    manifests = {}
    for release, folder in releases.items():
        track(folder / "manifest.json")
        data = load_json(folder / "manifest.json")
        manifests[release] = data["outputs" if release == "structure" else "files"]

    def read(release, name):
        path = releases[release] / name
        if track(path) != manifests[release][name]["sha256"]:
            raise ValueError(f"Released input failed verification: {name}")
        if path.suffix == ".parquet":
            return pd.read_parquet(path)
        return pd.read_csv(path, dtype={"eve_session_id": str, "recording_alias": str})

    route, trial = link(read)
    linked = route[route.has_gaze]
    if (len(linked) != 236 or linked.study_alias.nunique() != 59
            or not linked.groupby("study_alias").recording_alias.nunique().eq(1).all()):
        raise ValueError("Unexpected linked route inventory")
    quality = read("quality", "interval_quality.parquet").set_index("segment_id", verify_integrity=True)
    ranked = linked.assign(prior_quality=linked.segment_id.map(quality.any_on_display_percent))
    selected = []
    for _, group in ranked.groupby("condition_code"):
        group = group.sort_values(["prior_quality", "segment_id"])
        chosen = set()
        for percentile in [0, .5, 1]:
            available = group[~group.study_alias.isin(chosen)]
            target = group.prior_quality.quantile(percentile)
            index = (available.prior_quality - target).abs().idxmin()
            selected.append(index)
            chosen.add(group.loc[index, "study_alias"])
    pilot = extract(study, linked.loc[selected], quality, cfg, track, pilot=True)
    if len(pilot) != 12:
        raise ValueError("Pilot coverage failed")
    write_table(out / "pilot", records(pilot.merge(linked[["segment_id", "condition_code", "route_number"]],
                                                   on="segment_id", validate="many_to_one")))
    print("Pilot passed for six routes and both policies; proceeding to all linked routes.", flush=True)
    values = extract(study, linked, quality, cfg, track)
    replay = values.merge(pilot[["segment_id", "policy"]], on=["segment_id", "policy"], validate="one_to_one")
    order = ["segment_id", "policy"]
    pd.testing.assert_frame_equal(pilot.sort_values(order).reset_index(drop=True),
                                  replay.sort_values(order).reset_index(drop=True))
    features = linked.merge(values, on="segment_id", validate="one_to_many")
    if len(features) != 472 or features.samples_reconciled.sum() != 2 * 3310598:
        raise ValueError("Full feature coverage failed")
    trace = TRIAL + ["condition_code", "block_number", "route_number", "recording_alias",
                     "scene_interval_id_learning", "scene_interval_id_jrd", "response_local_wall_us",
                     "response_relative_us", "first_sample_at_or_after_log_index", "angular_error_deg", "solution_evidence"]
    for name, frame in {"route_outcomes": route, "jrd_trial_linkage": trial[trace],
                        "route_features": features, "coverage": summaries(features)}.items():
        write_table(out / name, records(frame))
        pd.testing.assert_frame_equal(pd.read_parquet(out / f"{name}.parquet"),
                                      frame.reset_index(drop=True), check_dtype=False)
    figures(out, linked, features)
    for path, digest in inputs.items():
        if sha256(root / path) != digest:
            raise ValueError(f"Frozen input changed: {path}")
    write_json(out / "sources.json", inputs)
    return {"linked_episodes": len(linked), "participants": linked.study_alias.nunique(),
            "jrd_trials": len(trial), "source_only_routes": len(route) - len(linked),
            "eligible_by_policy": features.groupby("policy").eligible.sum().astype(int).to_dict()}
