"""Participant-held-out assessment of incremental gaze prediction in Ismini."""

import numpy as np
import pandas as pd

from ip8.analysis.event_gate_report import records
from ip8.analysis.preparation import write_table
from ip8.analysis.rq3_phase3 import ELIGIBILITY, LABELS
from ip8.analysis.rq3_prepare import KEY, OUTCOME, POLICIES
from ip8.evaluation.grouped import grouped_predictions, ridge_predictions, split_participants
from ip8.evaluation.grouped import losses as grouped_losses
from ip8.io.tables import write_json
from ip8.provenance.store import sealed_file, sha256
from ip8.visualization.phase4 import setup


def predictors(data, family):
    quality = data.overall_support_percent if family == "episode" else data.local_coverage
    base = pd.DataFrame({
        "age_group_older": data.age_group.eq("Older").astype(float),
        "part2": data.phase.eq("Part2").astype(float),
        "position": data.observed_block_position,
        "quality": quality,
    })
    if family == "episode":
        for stimulus in ("P1M", "P1R", "P2A", "P2M", "P2R"):
            base[stimulus] = data.stimulus.eq(stimulus).astype(float)
    if family == "relative":
        base["exclusive_engagement"] = data.exclusive_total
        base["overlap_share"] = data.both_share
    return base.to_numpy(float), data[["gaze"]].to_numpy(float)


def validate_candidate(data, assignments, family, cfg):
    base, gaze = predictors(data, family)
    return grouped_predictions(data, assignments, base, gaze, cfg, KEY, OUTCOME,
                               ["age_group", "stimulus"], (0, 7))


def losses(pred, cfg, family_size, outcome=OUTCOME, ceiling=7):
    return grouped_losses(pred, cfg, family_size, outcome, ceiling)


def draw(out, summary):
    plt, save = setup(out)
    for family, group in summary[summary.cohort.eq("policy_eligible")].groupby("family"):
        keys = group.feature.unique()
        fig, ax = plt.subplots(figsize=(8, max(3, len(keys) * .36)))
        for policy, shift, color in [("Strict", -.13, "#32658a"), ("Flexible", .13, "#ad5e35")]:
            rows = group[group.policy.eq(policy)].set_index("feature").reindex(keys)
            available = rows.mae_gain.notna()
            shown = rows[available]
            ax.errorbar(shown.mae_gain, (np.arange(len(keys)) + shift)[available],
                        xerr=[shown.mae_gain - shown.lower_95, shown.upper_95 - shown.mae_gain],
                        fmt="o", ms=4, capsize=2, color=color, label=policy)
        ax.axvline(0, color="#888888", lw=.8)
        ax.set(yticks=range(len(keys)), yticklabels=[LABELS.get(key, key).split(" (+")[0] for key in keys],
               xlabel="Held-out MAE reduction in recall points (pointwise intervals)", title=family.title())
        ax.invert_yaxis()
        ax.legend()
        save(fig, f"held_out_{family}")


def run(root, out, cfg):
    sources = {}

    def read(release, name):
        folder = root / cfg[release]
        path, digest = sealed_file(folder, name)
        sources[path.relative_to(root).as_posix()] = digest
        return pd.read_parquet(path)

    episodes = read("prepared", "learning_episodes.parquet")
    aoi = read("prepared", "aoi_dwell.parquet")
    allocation = read("allocation", "allocation.parquet")
    population = episodes[["person_alias", "age_group"]].drop_duplicates()
    if len(population) != 81 or not population.person_alias.is_unique:
        raise ValueError("Unexpected participant roster")
    assignments = split_participants(population, cfg)
    inventory = [(episodes[episodes[flag]].assign(gaze=lambda d: d[feature]), "episode", feature)
                 for feature, flag in ELIGIBILITY.items()]
    inventory.extend((rows[rows.technical_base].assign(gaze=lambda d: d.dwell_fraction),
                      rows.family.iloc[0], feature) for feature, rows in aoi.groupby("aoi_id", sort=True))
    relative = allocation[allocation.eligible & allocation.comparator.eq("other_non_route")]
    inventory.append((relative.assign(gaze=relative.b1_only_share, local_coverage=relative.shared_coverage,
                                      stimulus="P1M"), "relative", "P1M:B1 relative allocation"))
    family_sizes = pd.Series([family for _, family, _ in inventory]).value_counts().to_dict()
    if family_sizes != {"episode": 4, "object": 34, "union": 2, "relative": 1}:
        raise ValueError("Unexpected prediction inventory")

    summaries, held_out, by_repeat = [], [], []
    for cohort, family, feature in inventory:
        strict, flexible = [cohort[cohort.policy.eq(policy)] for policy in POLICIES]
        shared = set(strict[KEY]) & set(flexible[KEY])
        for policy, label, sample in [("Strict", "policy_eligible", strict),
                                      ("Flexible", "policy_eligible", flexible),
                                      ("Strict", "common_policy", strict[strict[KEY].isin(shared)]),
                                      ("Flexible", "common_policy", flexible[flexible[KEY].isin(shared)])]:
            n_people = sample.person_alias.nunique()
            meta = dict(feature=feature, family=family, policy=policy, cohort=label)
            row = dict(**meta, people=n_people, episodes=len(sample), ceiling_n=int(sample[OUTCOME].eq(7).sum()))
            if n_people < cfg["minimum_people"]:
                summaries.append(dict(**row, status="insufficient_people"))
                continue
            pred = validate_candidate(sample, assignments, family, cfg)
            stats, repeats = losses(pred, cfg, family_sizes[family])
            summaries.append(dict(**row, status="evaluated", **stats))
            held_out.append(pred.assign(**meta))
            by_repeat.append(repeats.rename("mae_gain").reset_index().assign(**meta))
    summary = pd.DataFrame(summaries)
    for name, frame in {"fold_assignments": assignments, "prediction_summary": summary,
                        "held_out_predictions": pd.concat(held_out, ignore_index=True),
                        "repeat_results": pd.concat(by_repeat, ignore_index=True)}.items():
        write_table(out / name, records(frame))
    draw(out, summary)
    for path, digest in sources.items():
        if sha256(root / path) != digest:
            raise ValueError(f"Frozen source changed: {path}")
    write_json(out / "sources.json", sources)
    return {"candidates": len(inventory), "evaluated_policy_cohort_rows": int(summary.status.eq("evaluated").sum()),
            "participants": len(population), "repeats": len(cfg["seeds"])}
