"""P1M B1 attention allocation on shared visibility using frozen gaze masks."""

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from ip8.analysis.aoi_phase4 import cumulative_visible, visibility_clock
from ip8.analysis.aoi_phase6_measurement import union_clock
from ip8.analysis.event_gate_report import records
from ip8.analysis.preparation import write_table
from ip8.analysis.rq3_phase3 import design
from ip8.analysis.rq3_prepare import KEY, OUTCOME, POLICIES
from ip8.io.studio_aoi import read_studio_aois
from ip8.io.tables import load_json, write_json
from ip8.models.statistical.recall import fraction_effect, fractional_logit
from ip8.provenance.store import sha256
from ip8.studies import Study
from ip8.visualization.phase4 import setup


STATES = ("b1_only", "other_only", "both", "neither")


def intersect(left, right):
    edges = np.union1d(left[0], right[0])
    mid = (edges[1:] + edges[:-1]) / 2
    valid = [clock[1][np.searchsorted(clock[0], mid, side="right") - 1] for clock in (left, right)]
    mask = valid[0] & valid[1]
    return edges, mask, np.r_[0, np.cumsum(np.diff(edges) * mask)]


def summarize(mask, weights, eligible_view, bits, target_bit, comparator_bits):
    target_hit = (bits & target_bit) != 0
    other_hit = (bits & comparator_bits) != 0
    selected = eligible_view & mask
    states = (target_hit & ~other_hit, ~target_hit & other_hit,
              target_hit & other_hit, ~target_hit & ~other_hit)
    times = np.array([weights[selected & state].sum() for state in states]) / 1e6
    observed = weights[selected].sum() / 1e6
    if not np.isclose(times.sum(), observed, atol=1e-10, rtol=0):
        raise ValueError("Allocation states did not partition observed time")
    return dict(zip(STATES, times)), observed


def fit_rows(data, meta, cfg):
    step = cfg["step_fraction"]
    n = len(data)
    results = []
    if not data.person_alias.is_unique:
        raise ValueError("Expected one P1M episode per participant")
    specs = {
        "whole_b1_same_rows": ("dwell_fraction", []),
        "shared_window_b1": ("shared_b1", []),
        "reallocation": ("b1_only_share", ["exclusive_total", "both_share"]),
    }
    for name, (feature, controls) in specs.items():
        row = {**meta, "model": name, "people": n, "ceiling_n": int(data[OUTCOME].eq(7).sum()),
               "b1_only_positive": int(data.b1_only_share.gt(0).sum()),
               "other_only_positive": int(data.other_only_share.gt(0).sum()),
               "both_positive": int(data.both_share.gt(0).sum()),
               "other_only_at_least_step": int(data.other_only_share.ge(step).sum())}
        if n < cfg["minimum_people"]:
            results.append({**row, "status": "insufficient_people"})
            continue
        if name == "reallocation" and min(row["b1_only_positive"], row["other_only_positive"]) < cfg["minimum_positive_share"]:
            results.append({**row, "status": "insufficient_exclusive_support"})
            continue
        quality = "original_local_coverage" if name == "whole_b1_same_rows" else "shared_coverage"
        model_data = data.assign(local_coverage=data[quality],
                                 gaze_scaled=(data[feature] - data[feature].mean()) / step)
        _, full, _ = design(model_data, "primary", False)
        for col in controls:
            if data[col].nunique() > 1:
                full[col] = (data[col] - data[col].mean()) / step
        x = full.to_numpy(float)
        row["controls"] = ", ".join(full.columns)
        if np.linalg.matrix_rank(x) != x.shape[1] or n <= x.shape[1] + 4:
            results.append({**row, "status": "unsupported_design"})
            continue
        try:
            checks, fit = fractional_logit(x, data[OUTCOME].to_numpy(float) / 7, data.person_alias, False)
            row.update(checks)
            if fit is None:
                results.append({**row, "status": "unstable_fit"})
                continue
            effects = fraction_effect(x, fit, full.columns.get_loc("gaze"), 7)
            results.append({**row, "status": "estimated", **effects})
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            results.append({**row, "status": "fit_error", "warnings": str(error)})
    return results


def measure(root, cfg, read, track):
    preparation, release = cfg["prepared"], cfg["masks"]
    stimulus, target = cfg["stimulus"], cfg["target"]
    pilot = load_json(track("configs/studies/ismini_aoi_pilot.json"))
    imagery = pilot["imagery"]
    episodes = read(preparation, "learning_episodes.parquet")
    episodes = episodes[episodes.stimulus.eq(stimulus) & episodes.policy.eq("Strict")].set_index(KEY)
    nominal = read(preparation, "aoi_dwell.parquet")
    nominal = nominal[nominal.aoi_id.eq(f"{stimulus}:{target}")].set_index([KEY, "policy"])
    links = read(imagery.rsplit("/", 1)[0], "imagery/all_movie_interval_linkage.parquet").set_index(KEY)
    movies = read(imagery.rsplit("/", 1)[0], "imagery/movie_probes.parquet").set_index("file")
    objects = read_studio_aois(track(pilot["definitions"][stimulus]))
    names = [obj["name"] for obj in objects]
    target_index = names.index(target)
    study = Study(root, "ismini")
    track(study.config_path)
    track(study.manifest_path)
    geometry = {r.recording_id: r.geometry for r in study.recordings(episodes.recording_id.unique().tolist())}
    cache = {}
    rows = []
    for key, episode in episodes.iterrows():
        link = links.loc[key]
        if link.RecordingId != episode.recording_id or link.stimulus != stimulus + ".avi":
            raise ValueError("Episode-to-movie identity mismatch")
        movie = movies.loc[link.FileName]
        end = round(movie.source_duration_s * 1e6)
        width, height = (geometry[episode.recording_id][k] for k in ["display_width_px", "display_height_px"])
        x, y = -link.media_x_px, -link.media_y_px
        rect = (max(0, x), max(0, y), min(x + width, movie.source_width), min(y + height, movie.source_height))
        cache_key = (rect, end)
        if cache_key not in cache:
            clocks = {obj["name"]: visibility_clock(obj, rect, end, 1000) for obj in objects}
            peers = [name for name in names if name not in {target, "Route"}]
            comparators = {"other_non_route": peers, "route_only": ["Route"]}
            shared = {label: intersect(clocks[target], union_clock([clocks[name] for name in selection]))
                      for label, selection in comparators.items()}
            bits = {label: sum(1 << names.index(name) for name in selection)
                    for label, selection in comparators.items()}
            cache[cache_key] = clocks[target], shared, bits
        target_clock, shared_clocks, comparator_bits = cache[cache_key]
        start = max(0, int(link.movie_start_us))
        stop = min(end, int(link.movie_start_us) + episode.stop_us - episode.start_us)
        with np.load(read(release, f"sample_masks/{key}.npz"), allow_pickle=False) as masks:
            if list(masks["aoi_names"]) != names:
                raise ValueError("Frozen AOI bit positions differ from definitions")
            mt = masks["movie_time_us"]
            if not np.array_equal(mt, masks["recording_time_us"] - episode.start_us + link.movie_start_us):
                raise ValueError("Frozen sample clock mismatch")
            begin, finish = np.maximum(mt, start), np.minimum(mt + masks["source_support_us"], stop)
            domain = finish > begin
            if not np.array_equal(domain, masks["domain"]):
                raise ValueError("Frozen movie domain mismatch")
            lo, hi = begin[domain], finish[domain]
            stored = masks["domain_visible_us"][:, target_index]
            recreated = cumulative_visible(target_clock, hi) - cumulative_visible(target_clock, lo)
            np.testing.assert_allclose(recreated, stored, atol=.002, rtol=0)
            for policy in POLICIES:
                observed = masks[f"{policy}_observed"][domain]
                hits = masks[f"{policy}_hit_bits"][domain]
                original = nominal.loc[(key, policy)]
                target_hit = (hits & (1 << target_index)) != 0
                np.testing.assert_allclose(recreated[observed].sum() / 1e6, original.observed_visible_seconds, atol=2e-6)
                if original.observed_visible_seconds > 0:
                    np.testing.assert_allclose(recreated[target_hit].sum() / 1e6, original.dwell_seconds, atol=2e-6)
                for label in cfg["comparators"]:
                    clock = shared_clocks[label]
                    weight = cumulative_visible(clock, hi) - cumulative_visible(clock, lo)
                    if (weight > recreated + 1e-8).any() or (weight < -1e-8).any():
                        raise ValueError("Invalid shared sample exposure")
                    exposure = (cumulative_visible(clock, stop) - cumulative_visible(clock, start)) / 1e6
                    times, obs = summarize(weight > 0, weight, observed, hits, 1 << target_index, comparator_bits[label])
                    if obs > exposure + 1e-8:
                        raise ValueError("Observed time exceeds shared exposure")
                    coverage = obs / exposure if exposure else np.nan
                    passed = (exposure >= cfg["minimum_visible_seconds"] and obs >= cfg["minimum_observed_seconds"]
                              and coverage >= cfg["minimum_coverage"])
                    shares = {f"{name}_share": seconds / obs if obs else np.nan for name, seconds in times.items()}
                    rows.append({KEY: key, "policy": policy, "comparator": label,
                                 **{k: episode[k] for k in ["person_alias", "age_group", "phase", "observed_block_position", OUTCOME]},
                                 "dwell_fraction": original.dwell_fraction, "original_local_coverage": original.local_coverage,
                                 "original_eligible": bool(original.technical_base),
                                 "eligible": bool(passed and original.technical_base),
                                 "shared_visible_seconds": exposure, "shared_observed_seconds": obs,
                                 "shared_coverage": coverage, **{f"{k}_seconds": v for k, v in times.items()}, **shares,
                                 "shared_b1": shares["b1_only_share"] + shares["both_share"],
                                 "exclusive_total": shares["b1_only_share"] + shares["other_only_share"]})
    return pd.DataFrame(rows)


def figures(out, allocation, effects):
    plt, save = setup(out)
    eligible = allocation[allocation.eligible]
    state_cols = [f"{name}_share" for name in STATES]
    shares = eligible.groupby(["comparator", "policy"])[state_cols].mean()
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = [f"{comparator.replace('_', ' ')} / {policy}" for comparator, policy in shares.index]
    left = np.zeros(len(shares))
    for col, name, color in zip(state_cols, ["B1 only", "Comparator only", "Both", "Neither"],
                                ["#32658a", "#d38b42", "#825ca3", "#c8c8c8"]):
        widths = shares[col].to_numpy() * 100
        ax.barh(labels, widths, left=left, label=name, color=color)
        left += widths
    ax.set(xlabel="Mean participant share of observed common visibility (%)", xlim=(0, 100))
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(.5, 1))
    save(fig, "01_allocation_shares")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, sharex=True)
    primary = effects[effects.cohort.eq("policy_eligible")]
    models = ["whole_b1_same_rows", "shared_window_b1", "reallocation"]
    for ax, (comparator, group) in zip(axes, primary.groupby("comparator")):
        for policy, color, shift in [("Strict", "#32658a", -.15), ("Flexible", "#ad5e35", .15)]:
            rows = group[group.policy.eq(policy)].set_index("model").loc[models]
            good = rows.effect.notna()
            shown = rows[good]
            ax.errorbar(shown.effect, (np.arange(3) + shift)[good],
                        xerr=[shown.effect - shown.lower_95, shown.upper_95 - shown.effect],
                        fmt="o", capsize=3, color=color, label=f"{policy} (n={rows.people.iloc[0]})")
        ax.axvline(0, lw=.8, color="#888888")
        ax.set(title=comparator.replace("_", " "), xlabel="Recall points per +10 pp of gaze share")
        ax.legend()
    axes[0].set(yticks=np.arange(3), yticklabels=["Whole B1, same people", "Shared window B1", "Comparator to B1"],
                ylim=(2.6, -.6))
    save(fig, "02_allocation_effects")


def run(root, out, cfg):
    inputs = {}
    manifests = {}

    def track(path):
        path = root / path
        rel = path.relative_to(root).as_posix()
        if rel not in inputs:
            inputs[rel] = sha256(path)
        return path

    def read(folder, name):
        if folder not in manifests:
            manifests[folder] = load_json(track(f"{folder}/run.json"))
        path = track(f"{folder}/{name}")
        seal = manifests[folder]
        if seal["status"] != "complete" or seal["outputs"].get(name) != inputs[path.relative_to(root).as_posix()]:
            raise ValueError(f"Frozen source failed verification: {path}")
        return pd.read_parquet(path) if path.suffix == ".parquet" else path

    allocation = measure(root, cfg, read, track)
    if (len(allocation) != 81 * len(POLICIES) * len(cfg["comparators"])
            or allocation.duplicated(["policy", "comparator", KEY]).any()):
        raise ValueError("Incomplete allocation inventory")
    if not np.allclose(allocation.loc[allocation.shared_observed_seconds.gt(0),
                                      [f"{name}_share" for name in STATES]].sum(axis=1), 1, atol=1e-10):
        raise ValueError("Time shares did not close")
    rows = []
    for label, group in allocation.groupby("comparator"):
        keep = group[group.eligible]
        shared = set.intersection(*(set(keep.loc[keep.policy.eq(policy), KEY]) for policy in POLICIES))
        for policy in POLICIES:
            data = keep[keep.policy.eq(policy)]
            cohorts = {"policy_eligible": data, "common_policy": data[data[KEY].isin(shared)],
                       "high_coverage": data[data.shared_coverage.ge(cfg["high_coverage"])]}
            for name, subset in cohorts.items():
                rows.extend(fit_rows(subset, {"comparator": label, "policy": policy, "cohort": name}, cfg))
    effects = pd.DataFrame(rows)
    for _, idx in effects[effects.cohort.eq("policy_eligible") & effects.model.eq("reallocation")].groupby("policy").groups.items():
        p = effects.loc[idx, "p_value"]
        effects.loc[idx, "p_holm_two_comparators"] = np.where(
            p.notna(), multipletests(p.fillna(1), method="holm")[1], np.nan)
    for filename, frame in [("allocation", allocation), ("effects", effects)]:
        write_table(out / filename, records(frame))
        pd.testing.assert_frame_equal(pd.read_parquet(out / f"{filename}.parquet"), frame, check_dtype=False)
    figures(out, allocation, effects)
    for path, digest in inputs.items():
        if sha256(root / path) != digest:
            raise ValueError(f"Source changed during run: {path}")
    write_json(out / "sources.json", inputs)
    return {"allocation_rows": len(allocation), "model_rows": len(effects),
            "estimable_models": int(effects.status.eq("estimated").sum())}
