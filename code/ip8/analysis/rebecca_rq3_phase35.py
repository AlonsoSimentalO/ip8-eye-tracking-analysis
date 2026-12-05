"""Validate Rebecca temporal dispersion and recorded I-VT fixation duration."""

from collections import Counter

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pc
import pyarrow.parquet as pq
from statsmodels.stats.multitest import multipletests

from ip8.analysis.rebecca_rq3_phase3 import describe_outcome, evaluate, figures, save_table, sealed
from ip8.analysis.rebecca_rq3_prepare import FIELDS
from ip8.features.spatial import fuse, spatial_values, support_weights
from ip8.features.temporal import change, moment_row, rms_from_moments
from ip8.io.tables import load_json, sqlite_readonly, write_json
from ip8.provenance.store import sha256
from ip8.studies import Study


KEYS = ["ParticipantName", "RecordingName", "StudioTestName"]
EXPORT = [*KEYS, "EyeTrackerTimestamp", "GazePointIndex", "FixationFilter",
          "FixationIndex", "GazeEventType", "GazeEventDuration"]


def stream_recordings(path, study, track, extra_columns=()):
    """Keep one export recording at a time. Identity strings stay in memory."""
    database = study.base / "original_data/database.db3"
    track(database)
    with sqlite_readonly(database) as db:
        rows = list(db.execute(
            "SELECT r.RecordingId,p.Tag,r.Name,t.Name AS TestLabel FROM Recording r "
            "JOIN Participant p USING(ParticipantId) JOIN Test t USING(TestId)"
        ))
    identity = {(row["Tag"], row["Name"], row["TestLabel"]): row["RecordingId"] for row in rows}
    if len(rows) != len(identity):
        raise ValueError("Ambiguous historical reference identity")
    fields = [*EXPORT, *extra_columns]
    columns = {name: pa.string() for name in fields}
    reader = pc.open_csv(path, read_options=pc.ReadOptions(block_size=2**25),
                         parse_options=pc.ParseOptions(delimiter="\t"),
                         convert_options=pc.ConvertOptions(include_columns=fields, column_types=columns,
                                                           strings_can_be_null=True, null_values=["", "NaN", "nan"]))
    current, pieces, seen = None, [], set()
    for batch in reader:
        frame = batch.to_pandas()
        if not frame.GazePointIndex.notna().eq(frame.EyeTrackerTimestamp.notna()).all():
            raise ValueError("Export index and timestamp missingness disagree")
        frame = frame[frame.GazePointIndex.notna()]
        for key, group in frame.groupby(KEYS, sort=False, dropna=False):
            if key not in identity:
                raise ValueError("Unknown export group with sample rows")
            identifier = identity[key]
            if identifier != current:
                if current is not None:
                    yield current, pd.concat(pieces, ignore_index=True)
                if identifier in seen:
                    raise ValueError("Reference reopens a previously read recording")
                seen.add(identifier)
                current, pieces = identifier, []
            pieces.append(group.drop(columns=KEYS))
    if pieces:
        yield current, pd.concat(pieces, ignore_index=True)


def fixation_events(export, clock, cfg):
    raw = export[export.GazeEventType.eq("Fixation")].copy()
    if not raw.FixationIndex.notna().all() or not export.FixationFilter.eq("I-VT filter").all():
        raise ValueError("Expected identified events from Rebecca's historical I-VT filter")
    raw["sample"] = raw.index
    raw["duration"] = pd.to_numeric(raw.GazeEventDuration, errors="raise")
    events = raw.groupby("FixationIndex", sort=False).agg(
        lo=("sample", "min"), last=("sample", "max"), rows=("sample", "size"),
        duration_ms=("duration", "first"), minimum_ms=("duration", "min"),
        maximum_ms=("duration", "max"), duration_rows=("duration", "count"),
    ).reset_index(drop=True)
    first, last = events.lo.to_numpy(), events["last"].to_numpy()
    nominal = np.median(np.diff(clock))
    interval_ms = (clock[last] - clock[first] + nominal) / 1000
    events["duration_error_ms"] = abs(events.duration_ms - interval_ms)
    events["validated"] = (events.minimum_ms.eq(events.maximum_ms) & events.duration_rows.eq(events.rows)
                           & events.duration_ms.gt(0) & events.rows.eq(last - first + 1)
                           & events.duration_error_ms.le(cfg["fixation_max_duration_error_ms"]))
    return events


def temporal_bins(times, weights, xy, screen, start, stop, n):
    edges = np.linspace(start, stop, n + 1)
    bins, errors = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        clipped = np.maximum(0, np.minimum(times + weights, b) - np.maximum(times, a))
        summary = moment_row(xy[screen], clipped[screen])
        rms = rms_from_moments([summary])
        # Independent second-moment identity checks the weighted centered calculation.
        mass = summary["weight_us"]
        if mass:
            centered = summary["weighted_square_norm"] / mass
            centered -= (summary["weighted_x"] / mass)**2 + (summary["weighted_y"] / mass)**2
            errors.append(abs(rms - np.sqrt(max(0, centered))))
        bins.append({"rms": rms, "support": mass / (b - a)})
    return bins, max(errors, default=0)


def measure_route(row, full, record, events, cfg, gap):
    lo, hi = int(row.sample_start_index), int(row.sample_stop_index_exclusive)
    start, stop = int(row.start_us), int(row.stop_us)
    data = {k: v[lo:hi] for k, v in full.items()}
    times = data["recording_time_us"]
    if not np.array_equal(np.searchsorted(full["recording_time_us"], [start, stop]), [lo, hi]):
        raise ValueError("Frozen route boundaries disagree with native clock")
    weights, _ = support_weights(times, start, stop, gap)
    xy, _, screen, _, _ = fuse(data, record.geometry, 0 if row.policy == "Strict" else 1)
    if screen.any():
        np.testing.assert_allclose(spatial_values(xy, screen, weights)["rms_spatial_dispersion"],
                                   row.rms_spatial_dispersion, atol=1e-12, rtol=0)
    bins, error = temporal_bins(times, weights, xy, screen, start, stop, 10)
    fine, fine_error = temporal_bins(times, weights, xy, screen, start, stop, 20)
    expected = [getattr(row, f"bin_{i}_support_fraction") for i in range(1, 11)]
    np.testing.assert_allclose([b["support"] for b in bins], expected, atol=1e-10, rtol=0)
    if max(error, fine_error) > 1e-7:
        raise ValueError("Temporal RMS numerical validation failed")
    temporal = change(bins)
    edge = min(x["support"] for x in bins[:3] + bins[-3:])
    temp_ok = row.eligible and temporal is not None and edge >= cfg["temporal_edge_support"][row.policy]

    touching = events[events.lo.lt(hi) & events["last"].ge(lo)]
    contained = touching[touching.lo.ge(lo) & touching["last"].lt(hi)]
    validated = contained[contained.validated]
    started_outside = touching.shape[0] - contained.shape[0]
    cumulative = np.r_[0, np.cumsum(weights * screen)]
    total = np.r_[0, np.cumsum(weights)]
    a, b = validated.lo.to_numpy() - lo, validated["last"].to_numpy() + 1 - lo
    supported_events = validated[(cumulative[b] - cumulative[a]) >= cfg["fixation_min_event_support"] * (total[b] - total[a])]
    agreement = len(validated) / len(contained) if len(contained) else 0.
    fix_ok = (row.eligible and agreement >= cfg["fixation_min_reference_agreement"]
              and len(supported_events) >= cfg["fixation_min_events"])
    result = {
        "segment_id": row.segment_id, "policy": row.policy,
        "temporal_rms_change": temporal, "temporal_rms_change_20": change(fine),
        "temporal_eligible": temp_ok, "minimum_early_late_support": edge, "max_numerical_error": max(error, fine_error),
        "mean_fixation_duration_ms": supported_events.duration_ms.mean(),
        "fixation_eligible": fix_ok, "touching_events": len(touching), "boundary_censored_events": started_outside,
        "contained_events": len(contained), "validated_contained_events": len(validated),
        "supported_events": len(supported_events), "fixation_reference_agreement": agreement,
        "temporal_status": "eligible" if temp_ok else "phase12_ineligible" if not row.eligible else "early_late_support_or_undefined",
        "fixation_status": "eligible" if fix_ok else "phase12_ineligible" if not row.eligible else
        "insufficient_reference_agreement" if agreement < cfg["fixation_min_reference_agreement"] else "insufficient_events",
    }
    details = [{"segment_id": row.segment_id, "policy": row.policy, "bin": i, **b}
               for i, b in enumerate(bins, 1)]
    return result, details


def validate(root, out, cfg):
    study = Study(root, "rebecca")
    source, digest = sealed(root / cfg["prepared"], "route_features.parquet")
    seals = {source.relative_to(root).as_posix(): digest}

    def track(path):
        key = path.relative_to(root).as_posix()
        if key not in seals:
            seals[key] = sha256(path)
        return seals[key]

    protocol, protocol_hash = sealed(root / cfg["prepared"], "protocol.json")
    seals[protocol.relative_to(root).as_posix()] = protocol_hash
    gap = load_json(protocol)["gap_limit_us"]
    track(study.manifest_path)
    track(study.config_path)
    cols = ["segment_id", "policy", "study_alias", "recording_alias", "condition_code",
            "route_number", "sample_start_index", "sample_stop_index_exclusive", "start_us", "stop_us",
            "eligible", "rms_spatial_dispersion", *[f"bin_{i}_support_fraction" for i in range(1, 11)]]
    preparation = pd.read_parquet(source, columns=cols)
    recordings = {r.recording_id: r for r in study.recordings()}
    routes = {alias: sub for alias, sub in preparation.groupby("recording_alias")}
    reference = study.base / study.config["references"][0]
    frozen = study.base / "reports/phase_c/protocol.json"
    track(frozen)
    if track(reference) != load_json(frozen)["tsv_sha256"]:
        raise ValueError("Historical TSV differs from the validated original")
    output, bin_rows, audit = [], [], []
    for key, export in stream_recordings(reference, study, track):
        record = recordings[key]
        if track(record.parquet) != record.metadata["output_sha256"]:
            raise ValueError("Recovered sample file failed verification")
        frame = pq.read_table(record.parquet, columns=FIELDS + ["eye_tracker_timestamp_us"])
        full = {name: frame[name].combine_chunks().to_numpy() for name in FIELDS}
        clock = frame["eye_tracker_timestamp_us"].combine_chunks().to_numpy()
        tracker = pd.to_numeric(export.EyeTrackerTimestamp).to_numpy()
        index = pd.to_numeric(export.GazePointIndex).to_numpy()
        if not np.array_equal(clock, tracker) or not np.array_equal(index, np.arange(1, record.samples + 1)):
            raise ValueError("I-VT sample alignment disagrees with exact tracker clock or export index")
        events = fixation_events(export, clock, cfg)
        group = routes[record.alias]
        audit.append({"recording_alias": record.alias, "condition_code": group.condition_code.iloc[0],
                      "exact_samples": len(clock), "events": len(events), "validated_events": int(events.validated.sum()),
                      "duration_error_median_ms": events.duration_error_ms.median(),
                      "duration_error_p95_ms": events.duration_error_ms.quantile(.95),
                      "duration_error_max_ms": events.duration_error_ms.max()})
        for row in group.itertuples():
            summary, details = measure_route(row, full, record, events, cfg, gap)
            output.append(summary)
            bin_rows.extend(details)
        if len(audit) % 20 == 0:
            print(f"Validated I-VT and measured temporal RMS for {len(audit)} recordings", flush=True)

    evidence = pd.DataFrame(audit)
    features = preparation[cols[:6]].merge(pd.DataFrame(output), on=["segment_id", "policy"], validate="one_to_one")
    if evidence.exact_samples.sum() != 7058052 or len(evidence) != 59 or len(features) != 472 or len(bin_rows) != 4720:
        raise ValueError("Incomplete recording or route validation")
    metrics = []
    for policy, group in features.groupby("policy"):
        checked = group[group.temporal_eligible].dropna(subset=["temporal_rms_change_20"])
        correlation = checked[["temporal_rms_change", "temporal_rms_change_20"]].corr().iloc[0, 1]
        metrics.append({"policy": policy, "temporal_episodes": int(group.temporal_eligible.sum()),
                        "temporal_people": group.loc[group.temporal_eligible, "study_alias"].nunique(),
                        "temporal_resolution_comparisons": len(checked), "temporal_resolution_r": correlation,
                        "temporal_resolution_median_abs_diff": (checked.temporal_rms_change - checked.temporal_rms_change_20).abs().median(),
                        "temporal_max_numerical_error": group.max_numerical_error.max(),
                        "fixation_episodes": int(group.fixation_eligible.sum()),
                        "fixation_people": group.loc[group.fixation_eligible, "study_alias"].nunique()})
    metrics = pd.DataFrame(metrics)
    conditions = evidence.groupby("condition_code")[["events", "validated_events"]].sum()
    agreement = conditions.validated_events / conditions.events
    strict = metrics[metrics.policy.eq("Strict")].iloc[0]
    admission = {
        "temporal_rms_change": bool(strict.temporal_resolution_r >= cfg["temporal_min_resolution_correlation"]
                                    and strict.temporal_people >= cfg["minimum_people"]),
        "mean_fixation_duration_ms": bool(agreement.ge(cfg["fixation_min_reference_agreement"]).all()
                                          and strict.fixation_people >= cfg["minimum_people"]),
    }
    for name, data in {"extension_features": features, "temporal_bins": pd.DataFrame(bin_rows),
                       "ivt_recording_validation": evidence, "measurement_summary": metrics}.items():
        save_table(out, name, data)
    if any(sha256(root / rel) != h for rel, h in seals.items()):
        raise ValueError("Frozen validation source changed")
    write_json(out / "sources.json", seals)
    result = {"admission": admission, "event_agreement_by_condition": agreement.to_dict(),
              "episodes": len(features) // 2, "recordings": len(evidence)}
    write_json(out / "admission.json", result)
    return result


def model(root, out, cfg, validation):
    preparation, d0 = sealed(root / cfg["prepared"], "route_features.parquet")
    validated, d1 = sealed(validation, "extension_features.parquet")
    admission, d2 = sealed(validation, "admission.json")
    protocol, d3 = sealed(validation, "protocol.json")
    previous, d4 = sealed(root / cfg["prior_models"], "effects.parquet")
    if load_json(protocol) != cfg:
        raise ValueError("Feature thresholds must remain identical to the validated protocol")
    gated = load_json(admission)["admission"]
    context = ["segment_id", "policy", "study_alias", "recording_alias", "condition_code", "route_number"]
    data = pd.read_parquet(preparation).merge(pd.read_parquet(validated), on=context, validate="one_to_one")
    if len(data) != 472:
        raise ValueError("Outcome-to-extension registry is incomplete")
    features = {
        "temporal_rms_change": ("temporal_eligible", "Temporal RMS Change (+0.02)"),
        "mean_fixation_duration_ms": ("fixation_eligible", "Mean Fixation Duration (+25 ms)"),
    }
    manifest = {}
    for feature, (flag, _) in features.items():
        if not gated[feature]:
            manifest.setdefault("coverage", []).append({"gaze_metric": feature, "cohort": "measurement gate",
                                                       "status": "not_validated"})
            continue
        eligible = data[data[flag]]
        strict = eligible[eligible.policy.eq("Strict")]
        cohorts = {"Strict primary": strict, "Flexible sensitivity": eligible[eligible.policy.eq("Flexible")],
                   "Strict recognition restriction": strict[strict.recognition_hr_gt_half]}
        for label, sample in cohorts.items():
            status = "estimated" if sample.study_alias.nunique() >= cfg["minimum_people"] else "insufficient_support"
            manifest.setdefault("coverage", []).append({"gaze_metric": feature, **describe_outcome(sample, label),
                                                       "status": status, "A_episodes": int(sample.condition_code.eq("A").sum()),
                                                       "B_episodes": int(sample.condition_code.eq("B").sum())})
            if status != "estimated":
                continue
            settings = {"feature_steps": {feature: cfg["feature_steps"][feature]}}
            for name, results in evaluate(sample, label, settings).items():
                # Matched baseline diagnostics are specific to the eligible feature cohort.
                manifest.setdefault(name, []).extend({"gaze_metric": feature, **row} for row in results)
    tables = {name: pd.DataFrame(rows) for name, rows in manifest.items()}
    prior = pd.read_parquet(previous)
    effects = tables.get("effects", pd.DataFrame(columns=prior.columns))
    primary = effects.cohort.eq("Strict primary")
    if primary.any():
        p = effects.loc[primary].set_index("feature").p_value.reindex(features).fillna(1)
        adjusted = dict(zip(p.index, multipletests(p, method="holm")[1]))
        effects.loc[primary, "p_holm_extension"] = effects.loc[primary, "feature"].map(adjusted)
    consolidated = pd.concat([prior.assign(stage="Phase 3"), effects.assign(stage="Phase 3.5")],
                             ignore_index=True)
    primary = consolidated.cohort.eq("Strict primary")
    planned = ["rms_spatial_dispersion", "normalized_grid_entropy", *features]
    p = consolidated.loc[primary].set_index("feature").p_value.reindex(planned).fillna(1)
    adjusted = dict(zip(p.index, multipletests(p, method="holm")[1]))
    consolidated.loc[primary, "p_holm_all_four"] = consolidated.loc[primary, "feature"].map(adjusted)
    tables["consolidated_effects"] = consolidated
    for name, data in tables.items():
        save_table(out, name, data)
    fitted = [name for name in features if name in set(effects.feature)]
    if fitted:
        figures(out, effects, tables["residuals"], fitted, [features[name][1] for name in fitted])
    sources = {path.relative_to(root).as_posix(): d for path, d in
               ((preparation, d0), (validated, d1), (admission, d2), (protocol, d3), (previous, d4))}
    if any(sha256(root / path) != digest for path, digest in sources.items()):
        raise ValueError("Frozen model inputs changed")
    write_json(out / "sources.json", sources)
    return {"validated_features": gated, "extension_associations": len(effects), "consolidated_rows": len(consolidated)}
