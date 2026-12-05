"""Generate full Mixed-only sample dwell ledgers from the frozen Ismini release."""
from pathlib import Path
import numpy as np
import pandas as pd
from ip8.analysis.event_gate_report import records, table
from ip8.analysis.preparation import write_table
from ip8.features.aoi import contains, polygon_at, visible
from ip8.features.episodes import learning_arrays
from ip8.features.spatial import fuse, support_weights
from ip8.io.studio_aoi import read_studio_aois
from ip8.io.tables import load_json, write_json
from ip8.provenance.store import fingerprint
from ip8.studies import Study
from ip8.surveys.sources import file_guard, verify_guard


def visibility_clock(obj, rect, end, step):
    """Represent visibility by midpoint cells, split at every supplied keyframe."""
    knots = [f["time_us"] for f in obj["keyframes"] if 0 < f["time_us"] < end]
    edges = np.union1d(np.arange(0, end, step), [*knots, end])
    polygons, active = polygon_at(obj, (edges[1:] + edges[:-1]) / 2)
    mask = active & visible(polygons, rect)
    return edges, mask, np.r_[0, np.cumsum(np.diff(edges) * mask)]


def cumulative_visible(clock, times):
    edges, mask, cumulative = clock
    times = np.clip(times, edges[0], edges[-1])
    index = np.minimum(np.searchsorted(edges, times, side="right") - 1, len(mask) - 1)
    return cumulative[index] + (times - edges[index]) * mask[index]


def inside_view(polygons, points, rect):
    left, top, right, bottom = rect
    in_view = ((points[:, 0] >= left) & (points[:, 0] <= right) &
               (points[:, 1] >= top) & (points[:, 1] <= bottom))
    return in_view & contains(polygons, points)


def run(root, out):
    root, out = Path(root), Path(out)
    before = file_guard(root)
    inputs = {}

    def track(path):
        inputs[path.relative_to(root).as_posix()] = fingerprint(path)

    pilot = root / "configs/studies/ismini_aoi_pilot.json"
    track(pilot)
    cfg = load_json(pilot)
    protocol = {
        "date": "2026-11-21",
        "movie_clock": "Native clock minus interval onset plus recorded movie start, at nominal 1x.",
        "domain": "Intersection of captured episode and actual source-movie duration. Tail rows retained and flagged.",
        "visibility": "1ms midpoint cells split at keyframes, with 0.5ms convergence check. Shared integral for exposure and support.",
        "membership": "Linear polygon at native sample time, activity stepped from left keyframe. Clip support to movie domain.",
        "local_coverage_flags": [0.5, 0.8],
        "brief_visibility_seconds": 1,
        "scope": "All Mixed episodes, both masks. Coverage flags are descriptive. No inferred object equivalence across routes.",
        "uncertainty": "Reuse pilot offsets one factor at a time for Route on both routes. Fixed native support and exposure window.",
    }
    write_json(out / "protocol.json", protocol)
    registry_base = root / "runs/2026-11-16_ismini_rq1_phase5_v1"
    policies = {}
    for policy in cfg["policies"]:
        path = registry_base / policy / "episode_registry.parquet"
        track(path)
        policies[policy] = pd.read_parquet(path).set_index("media_interval_id", drop=False)
    strict = policies["Strict"]
    mixed = strict[strict.stimulus.isin(cfg["definitions"])]
    if len(strict) != 483 or len(mixed) != 161 or not strict.index.is_unique:
        raise ValueError("Unexpected source cohort")
    imagery = root / cfg["imagery"]
    for name in ["all_movie_interval_linkage.parquet", "movie_probes.parquet"]:
        track(imagery / name)
    links = pd.read_parquet(imagery / "all_movie_interval_linkage.parquet").set_index("media_interval_id")
    probes = pd.read_parquet(imagery / "movie_probes.parquet").set_index("file")
    definitions = {}
    for stimulus, path in cfg["definitions"].items():
        track(root / path)
        definitions[stimulus] = read_studio_aois(root / path)
        movie = links.loc[links.stimulus == stimulus + ".avi", "FileName"].unique()
        if len(movie) != 1:
            raise ValueError("Ambiguous movie source")
        track(root / "Ismini/data/ismini_original_data/Movies" / movie[0])
    study = Study(root, "ismini")
    labels = out / "sample_masks"
    labels.mkdir()
    geometry_cache, visibility_checks, rows, episode_rows, perturbations = {}, [], [], [], []
    variants = [(ms, 0, 0) for ms in cfg["temporal_offsets_ms"]] + [
        (0, x, y) for x, y in cfg["spatial_offsets_px"] if x or y]
    for episode, recording, data in learning_arrays(study, records(mixed), track):
        link = links.loc[episode["media_interval_id"]]
        if link.RecordingId != episode["recording_id"] or link.stimulus != episode["stimulus"] + ".avi":
            raise ValueError("Episode and media keys differ")
        stimulus = episode["stimulus"]
        objects = definitions[stimulus]
        probe = probes.loc[link.FileName]
        end = round(probe.source_duration_s * 1e6)
        width, height = (recording.geometry[k] for k in ["display_width_px", "display_height_px"])
        offset = -np.array([link.media_x_px, link.media_y_px])
        rect = (max(0, offset[0]), max(0, offset[1]), min(offset[0]+width, probe.source_width),
                min(offset[1]+height, probe.source_height))
        cache_key = (stimulus, *rect)
        if cache_key not in geometry_cache:
            geometry_cache[cache_key] = [visibility_clock(o, rect, end, 1000) for o in objects]
            for o, clock in zip(objects, geometry_cache[cache_key]):
                refined = visibility_clock(o, rect, end, 500)
                visibility_checks.append({"stimulus": stimulus, "viewport": str(rect), "aoi_name": o["name"],
                    "visible_seconds_1ms": float(clock[2][-1]/1e6),
                    "absolute_difference_500us_seconds": float(abs(clock[2][-1]-refined[2][-1])/1e6)})
        clocks = geometry_cache[cache_key]
        t = data["recording_time_us"]
        weights, _ = support_weights(t, episode["start_us"], episode["stop_us"])
        movie_start = int(link.movie_start_us)
        start = max(0, movie_start)
        stop = min(end, movie_start + episode["stop_us"] - episode["start_us"])
        mt = t - episode["start_us"] + movie_start
        lo, hi = np.maximum(mt, start), np.minimum(mt + weights, stop)
        domain = hi > lo
        if stop <= start or not domain.any():
            raise ValueError("Empty source movie support")
        begin, finish = lo[domain], hi[domain]
        context = {k: episode[k] for k in ["media_interval_id", "recording_id", "recording_alias",
                   "person_alias", "age_group", "stimulus", "parquet_path"]}
        context.update({"media_id": link.MediaId, "test_id": link.TestId, "movie_file": link.FileName})
        episode_rows.append({**context, "native_rows": len(t), "movie_domain_support_rows": int(domain.sum()),
            "post_movie_rows": int((mt >= end).sum()), "pre_movie_rows": int((mt < 0).sum()),
            "source_movie_duration_seconds": end/1e6, "nominal_movie_window_seconds": (stop-start)/1e6,
            "post_movie_capture_envelope_seconds": max(0, movie_start+episode["stop_us"]-episode["start_us"]-end)/1e6})
        masks = {"recording_time_us": t, "movie_time_us": mt, "domain": domain,
                 "post_movie": mt >= end, "source_support_us": weights,
                 "aoi_names": np.array([o["name"] for o in objects])}
        views = {}
        for policy, code in cfg["policies"].items():
            xy, _, on_screen, _, _ = fuse(data, recording.geometry, max_validity=code)
            points = xy[domain] * [width, height] + offset
            supported = on_screen[domain] & (points[:, 0] >= rect[0]) & (points[:, 0] <= rect[2]) & (
                points[:, 1] >= rect[1]) & (points[:, 1] <= rect[3])
            views[policy] = (points, supported)
            masks[policy+"_observed"] = domain.copy()
            masks[policy+"_observed"][domain] = supported
            masks[policy+"_hit_bits"] = np.zeros(len(t), dtype=np.uint32)
        visible_weights = np.empty((len(begin), len(objects)), dtype=np.float32)
        for j, (obj, clock) in enumerate(zip(objects, clocks)):
            visible_us = cumulative_visible(clock, finish) - cumulative_visible(clock, begin)
            visible_weights[:, j] = visible_us
            total = float(cumulative_visible(clock, stop) - cumulative_visible(clock, start))
            poly, active = polygon_at(obj, mt[domain])
            for policy, (points, supported) in views.items():
                hit = active & supported & inside_view(poly, points, rect) & (visible_us > 0)
                observed = float(visible_us[supported].sum())
                dwell = float(visible_us[hit].sum())
                if not 0 <= dwell <= observed + 1e-6 or not observed <= total + 1e-6:
                    raise ValueError("Inconsistent dwell or visibility denominator")
                fraction = dwell / observed if observed else None
                coverage = observed / total if total else None
                masks[policy+"_hit_bits"][domain] |= hit.astype(np.uint32) << j
                rows.append({**context, "policy": policy, "aoi_name": obj["name"],
                    "aoi_id": stimulus + ":" + obj["name"], "visible_seconds": total/1e6,
                    "observed_visible_seconds": observed/1e6,
                    "dwell_seconds": dwell/1e6 if observed else None, "dwell_fraction": fraction,
                    "local_coverage": coverage, "coverage_at_least_50pct": coverage is not None and coverage >= .5,
                    "coverage_at_least_80pct": coverage is not None and coverage >= .8,
                    "brief_visibility_under_1s": 0 < total < 1e6,
                    "measurement_status": "invisible" if total == 0 else "unobserved" if not observed else "observed",
                    "prior_episode_eligible": bool(policies[policy].loc[episode["media_interval_id"], "eligible"])})
            if obj["name"] != "Route":
                continue
            for ms, dx, dy in variants:
                shift = round(ms * 1000)
                test_w = cumulative_visible(clock, finish + shift) - cumulative_visible(clock, begin + shift)
                test_poly, test_active = (poly, active) if shift == 0 else polygon_at(obj, mt[domain]+shift)
                test_time = mt[domain]+shift
                test_active = test_active & (test_time >= start) & (test_time < stop)
                if shift:
                    test_w = (cumulative_visible(clock, np.minimum(finish+shift, stop))
                              - cumulative_visible(clock, np.clip(begin+shift, start, stop)))
                    test_w = np.maximum(0, test_w)
                    test_w[np.logical_not((test_time >= start) & (test_time < stop))] = 0
                for policy, (points, supported) in views.items():
                    hit = test_active & supported & inside_view(test_poly, points + [dx, dy], rect)
                    observed = float(test_w[supported].sum())
                    perturbations.append({**context, "policy": policy, "offset_ms": ms,
                        "dx_px": dx, "dy_px": dy, "observed_visible_seconds": observed/1e6,
                        "dwell_fraction": float(test_w[hit].sum()/observed) if observed else None})
        masks["domain_visible_us"] = visible_weights
        np.savez_compressed(labels / (episode["media_interval_id"] + ".npz"), **masks)
        if len(episode_rows) % 20 == 0:
            print(f"Measured {len(episode_rows)} of 161 Mixed episodes", flush=True)
    ledger = pd.DataFrame(episode_rows)
    results = pd.DataFrame(rows)
    pert = pd.DataFrame(perturbations)
    if len(ledger) != 161 or len(results) != 161*2*17 or len(pert) != 161*2*len(variants):
        raise ValueError("Incomplete Mixed extraction")
    write_table(out / "episode_diagnostics", records(ledger))
    write_table(out / "visibility_precision", visibility_checks)
    write_table(out / "route_sensitivity", records(pert))
    registry = strict[["media_interval_id", "person_alias", "age_group", "stimulus", "recording_id", "samples"]].copy()
    registry["aoi_status"] = np.where(registry.index.isin(mixed.index), "measured_mixed", "no_validated_annotations")
    write_table(out / "all483_registry", records(registry))
    summary = report(out, results, ledger, pert, visibility_checks)
    preservation = verify_guard(root, before)
    if not preservation["passed"] or not all(fingerprint(root/p) == old for p, old in inputs.items()):
        raise ValueError("Consumed or protected source changed")
    write_json(out / "inputs.json", inputs)
    write_json(out / "preservation.json", preservation)
    write_json(out / "summary.json", summary)
    return summary


def report(out, values, ledger, sensitivity, precision):
    from ip8.visualization.phase4 import setup
    baseline = values[values.aoi_name == "Route"][["media_interval_id", "policy", "dwell_fraction"]]
    variation = sensitivity.merge(baseline, on=["media_interval_id", "policy"],
                                  suffixes=("", "_base"), validate="many_to_one")
    variation["absolute_change"] = abs(variation.dwell_fraction - variation.dwell_fraction_base)
    by_episode = variation.groupby(["media_interval_id", "policy"]).absolute_change.max().rename("max_absolute_change").reset_index()
    write_table(out / "route_stability", records(by_episode))
    plt, save = setup(out)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    for i, policy in enumerate(["Strict", "Flexible"]):
        folder = out / policy
        group = values[values.policy == policy]
        write_table(folder / "dwell", records(group))
        coverage = group.groupby(["stimulus", "age_group"]).agg(
            episodes=("media_interval_id", "nunique"), participants=("person_alias", "nunique"),
            object_rows=("aoi_name", "size"), observed=("dwell_fraction", "count"),
            at_least_80pct=("coverage_at_least_80pct", "sum")).reset_index()
        write_table(folder / "coverage", records(coverage))
        (folder / "README.md").write_text(f"# {policy} Mixed dwell\n\n{table(coverage)}\n\n"
            "Object-level measures and quality flags are in dwell.csv and dwell.parquet.\n", encoding="utf-8")
        for j, stimulus in enumerate(["P1M", "P2M"]):
            ax = axes[i,j]
            for age in ["Younger", "Older"]:
                route = group[(group.stimulus == stimulus) & (group.age_group == age) & (group.aoi_name == "Route")]
                ax.scatter(route.local_coverage, route.dwell_fraction, s=14, alpha=.65, label=age)
            ax.set(title=f"{policy} {stimulus}", xlabel="Observed / visible time",
                   ylabel="Route dwell / observed-visible time", xlim=(-.03,1.03), ylim=(-.03,1.03))
            ax.legend(fontsize=8)
    save(fig, "route_dwell_and_coverage")
    status = values.groupby(["policy", "stimulus", "measurement_status"]).size().rename("rows").reset_index()
    write_table(out / "measurement_status", records(status))
    summary = {"episodes": len(ledger), "participants": int(ledger.person_alias.nunique()),
               "native_rows": int(ledger.native_rows.sum()), "post_movie_rows": int(ledger.post_movie_rows.sum()),
               "episodes_with_post_movie_rows": int((ledger.post_movie_rows>0).sum()),
               "object_policy_rows": len(values), "maximum_visibility_refinement_seconds": max(
                   row["absolute_difference_500us_seconds"] for row in precision),
               "stimuli": ledger.groupby("stimulus").size().to_dict(),
               "policies": {}}
    for policy, group in values.groupby("policy"):
        s = by_episode[by_episode.policy == policy].max_absolute_change
        summary["policies"][policy] = {"defined": int(group.dwell_fraction.notna().sum()),
            "coverage_80pct": int(group.coverage_at_least_80pct.sum()),
            "route_median_max_fraction_change": float(s.median()),
            "route_cases_above_5pp": int((s>.05).sum())}
    (out / "README.md").write_text(f"""# Ismini Phase 4 Mixed AOI Dwell Time

The release covers {summary['episodes']} episodes from {summary['participants']} people,
with {summary['native_rows']:,} native sample clocks retained in the compact masks.

- [Strict](Strict/README.md) and [Flexible](Flexible/README.md) include all object estimates.
- [Route dwell and coverage](figures/route_dwell_and_coverage.png) compares both routes and policies.
- [Episode diagnostics](episode_diagnostics.csv) include after-movie samples and source keys.
- [All 483 episode statuses](all483_registry.csv) retain the experiment inventory.
- [Route perturbations](route_sensitivity.csv) include the original one-factor pilot offsets.
- [Visibility precision](visibility_precision.csv) compares 1ms and 0.5ms integration.

The saved protocol specifies the nominal movie clock and source-duration boundary.
After-movie clocks stay in the masks outside the measurement domain. AOI visibility
uses one shared integral for independent movie exposure and native sample support.
Gaze membership is evaluated at the native sample timestamp. An observed zero has
a positive denominator. Invisible or unobserved rows have undefined dwell.
Object overlaps are preserved and individual dwell values should not be added.

Coverage flags at 50% and 80%, a brief-visibility flag and prior episode eligibility
are available for review. Every episode/object combination is retained. Original
AOI labels are local to each route. Route denotes the annotated road region on
both movies. Its two polygons can have different geometry and exposure.

P1M has historical hit reproduction evidence. P2M uses supplied dynamic geometry
and the same nominal timing rule with weaker validation. Recording-specific physical
display timing and full semantic landmark roles remain uncertain.

In sample_masks, each file is keyed by media interval ID. Rows follow the original
sample clock. Bit j corresponds to aoi_names[j]. domain_visible_us stores visibility
weights only for rows selected by domain, in that order. Use the observed flag and
the relevant bit to reconstruct numerator and denominator.

Reproduce with `.venv/Scripts/python.exe -B -m ip8 ismini-aoi-phase4 --output runs/NEW_aoi_phase4`.
""", encoding="utf-8")
    return summary
