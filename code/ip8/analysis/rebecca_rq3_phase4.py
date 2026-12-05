"""Compare held-out JRD error for a task baseline and four gaze features."""

import numpy as np
import pandas as pd

from ip8.analysis.rebecca_rq3_phase3 import design, save_table
from ip8.evaluation.grouped import grouped_predictions, losses, split_participants
from ip8.io.tables import load_json, write_json
from ip8.provenance.store import sealed_file as sealed
from ip8.provenance.store import sha256
from ip8.visualization.phase4 import setup


METRICS = {
    "rms_spatial_dispersion": ("eligible", "Global RMS"),
    "normalized_grid_entropy": ("eligible", "Grid Entropy"),
    "temporal_rms_change": ("temporal_eligible", "Temporal RMS Change"),
    "mean_fixation_duration_ms": ("fixation_eligible", "Mean Fixation Duration"),
}
IDENTITY = ["segment_id", "policy", "study_alias", "recording_alias", "condition_code", "route_number"]
CONTEXT = ["condition_code", "route_number", "block_number"]


def draw(out, results):
    plt, save = setup(out)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for policy, shift, color in [("Strict", -.15, "#32658a"), ("Flexible", .15, "#ad5e35")]:
        rows = results[results.policy.eq(policy)].set_index("feature").loc[list(METRICS)]
        effect = rows.mae_gain.to_numpy()
        ax.errorbar(effect, np.arange(len(rows)) + shift,
                    xerr=[effect - rows.lower_95.to_numpy(), rows.upper_95.to_numpy() - effect],
                    fmt="o", color=color, capsize=3, label=policy)
    ax.axvline(0, lw=.8, color="#888888")
    ax.set(yticks=np.arange(len(METRICS)), yticklabels=[label for _, label in METRICS.values()],
           xlabel="Held-out MAE reduction in JRD degrees (pointwise 95% intervals)")
    ax.invert_yaxis()
    ax.legend()
    save(fig, "01_held_out_mae_gain")


def run(root, out, cfg):
    prepared, d0 = sealed(root / cfg["prepared"], "route_features.parquet")
    validated, d1 = sealed(root / cfg["validation"], "extension_features.parquet")
    admission, d2 = sealed(root / cfg["validation"], "admission.json")
    if not all(load_json(admission)["admission"].get(name, False)
               for name in ("temporal_rms_change", "mean_fixation_duration_ms")):
        raise ValueError("Extension metric admission has not passed")
    sources = {path.relative_to(root).as_posix(): h for path, h in ((prepared, d0), (validated, d1), (admission, d2))}
    data = pd.read_parquet(prepared).merge(pd.read_parquet(validated), on=IDENTITY, validate="one_to_one")
    if len(data) != 472:
        raise ValueError("Incomplete feature registry")
    data = data.rename(columns={"study_alias": "person_alias"})
    people = data[["person_alias", "condition_code"]].drop_duplicates()
    if len(people) != 59 or not people.person_alias.is_unique:
        raise ValueError("Unexpected participant roster")
    assignments = split_participants(people, cfg, strata="condition_code")
    summaries, predictions, repeats = [], [], []
    for metric, (flag, _) in METRICS.items():
        for policy in ("Strict", "Flexible"):
            sample = data[data.policy.eq(policy) & data[flag]].sort_values(["person_alias", "segment_id"])
            base = design(sample).drop(columns="Intercept").to_numpy(float)
            gaze = sample[[metric]].to_numpy(float)
            held = grouped_predictions(sample, assignments, base, gaze, cfg, "segment_id",
                                       "jrd_mean_deg", CONTEXT, (0, 180))
            result, per_repeat = losses(held, cfg, len(METRICS), outcome="jrd_mean_deg", ceiling=None)
            for name in ("baseline_ceiling_mae", "gaze_ceiling_mae"):
                result.pop(name)
            meta = {"feature": metric, "policy": policy}
            summaries.append({**meta, "episodes": len(sample), "people": sample.person_alias.nunique(), **result})
            predictions.append(held.assign(**meta))
            repeats.append(per_repeat.rename("mae_gain").reset_index().assign(**meta))
    summary = pd.DataFrame(summaries)
    for name, frame in {"prediction_summary": summary, "fold_assignments": assignments,
                        "held_out_predictions": pd.concat(predictions, ignore_index=True),
                        "repeat_results": pd.concat(repeats, ignore_index=True)}.items():
        save_table(out, name, frame)
    draw(out, summary)
    if any(sha256(root / rel) != h for rel, h in sources.items()):
        raise ValueError("Frozen source changed during benchmark")
    write_json(out / "sources.json", sources)
    return {"features": len(METRICS), "policy_comparisons": len(summary), "participants": len(people),
            "repeats": len(cfg["seeds"]), "prediction_rows": sum(len(frame) for frame in predictions)}
