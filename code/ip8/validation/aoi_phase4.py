"""Reconcile released Mixed dwell with saved native-time ledgers."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from ip8.analysis.event_gate_report import records, table
from ip8.analysis.preparation import write_table
from ip8.io.studio_aoi import read_studio_aois
from ip8.io.tables import load_json, write_json
from ip8.provenance.store import fingerprint, finish_run, new_run, sha256


def audit(root, source, out):
    manifest = load_json(source/"run.json")
    if manifest["status"] != "complete":
        raise ValueError("Phase 4 is not sealed complete")
    for path, expected in manifest["outputs"].items():
        if sha256(source/path) != expected:
            raise ValueError(f"Phase 4 seal mismatch in {path}")
    for path, expected in load_json(source/"inputs.json").items():
        if fingerprint(root/path) != expected:
            raise ValueError(f"Source fingerprint mismatch in {path}")
    episodes = pd.read_parquet(source/"episode_diagnostics.parquet").set_index("media_interval_id")
    values = {p: pd.read_parquet(source/p/"dwell.parquet").set_index(["media_interval_id","aoi_name"])
              for p in ["Strict","Flexible"]}
    status = pd.read_parquet(source/"all483_registry.parquet")
    if (not status.media_interval_id.is_unique or len(status) != 483 or
        set(status.loc[status.aoi_status=="measured_mixed","media_interval_id"]) != set(episodes.index)):
        raise ValueError("Registry coverage mismatch")
    cfg = load_json(root/"configs/studies/ismini_aoi_pilot.json")
    last = {s:{o["name"]: o["keyframes"][-1]["time_us"] for o in read_studio_aois(root/p)}
            for s,p in cfg["definitions"].items()}
    held, errors, seen = [], [], set()
    for file in (source/"sample_masks").glob("*.npz"):
        key = file.stem
        episode = episodes.loc[key]
        seen.add(key)
        with np.load(file) as stored:
            t = stored["recording_time_us"]
            domain = stored["domain"]
            tail = stored["post_movie"]
            weights = stored["domain_visible_us"].astype(float)
            time = stored["movie_time_us"][domain]
            if (len(t)!=episode.native_rows or not np.all(np.diff(t)>0) or
                int(tail.sum())!=episode.post_movie_rows or int(domain.sum())!=episode.movie_domain_support_rows or
                (domain & tail).any() or np.any(weights<0) or
                np.any(weights>stored["source_support_us"][domain,None]+1e-7)):
                raise ValueError("Native timeline reconciliation failed")
            for policy, df in values.items():
                observed_mask = stored[policy+"_observed"]
                bits = stored[policy+"_hit_bits"]
                if np.any(bits[~observed_mask]) or np.any(observed_mask & ~domain):
                    raise ValueError("Hit or observed clock outside supported data")
                local = df.loc[key]
                for j, name in enumerate(stored["aoi_names"]):
                    row = local.loc[name]
                    hit = ((bits[domain] >> j) & 1).astype(bool)
                    observed = observed_mask[domain]
                    denom = weights[observed,j].sum()/1e6
                    numerator = weights[hit,j].sum()/1e6
                    errors.append(abs(denom-row.observed_visible_seconds))
                    if denom:
                        errors.extend([abs(numerator-row.dwell_seconds), abs(numerator/denom-row.dwell_fraction)])
                        if not 0 <= row.dwell_fraction <= 1+1e-12:
                            raise ValueError("Unbounded dwell fraction")
                    elif pd.notna(row.dwell_fraction) or pd.notna(row.dwell_seconds):
                        raise ValueError("Undefined dwell converted to zero")
                    if pd.notna(row.local_coverage) and not 0 <= row.local_coverage <= 1+1e-12:
                        raise ValueError("Local coverage is out of range")
                    # Attribute support by the sample's evaluation time, with no reclassification.
                    after = time > last[episode.stimulus][name]
                    held.append({"media_interval_id":key, "stimulus":episode.stimulus, "aoi_name":name,
                        "policy":policy, "last_keyframe_us":last[episode.stimulus][name],
                        "observed_visible_after_last_keyframe_seconds":float(weights[observed & after,j].sum()/1e6),
                        "dwell_after_last_keyframe_seconds":float(weights[hit & after,j].sum()/1e6)})
    if set(episodes.index) != seen or not errors or max(errors)>1e-9:
        raise ValueError("Saved mask accounting did not reproduce all dwell rows")
    perturbations = pd.read_parquet(source/"route_sensitivity.parquet").query("offset_ms==0 and dx_px==0 and dy_px==0")
    for policy, df in values.items():
        expected = df.xs("Route",level="aoi_name").dwell_fraction
        actual = perturbations[perturbations.policy==policy].set_index("media_interval_id").dwell_fraction
        if len(actual)!=len(expected) or not np.allclose(expected,actual.reindex(expected.index),equal_nan=True,atol=1e-12,rtol=0):
            raise ValueError("Zero-offset perturbation must reproduce Route dwell")
    for png in source.rglob("*.png"):
        with Image.open(png) as img:
            img.verify()
    write_table(out/"terminal_geometry_hold",held)
    summary = pd.DataFrame(held)
    regions = summary[summary.aoi_name=="Route"].groupby(["stimulus","policy"]).agg(
        episodes=("media_interval_id","size"),
        episodes_with_observed_hold=("observed_visible_after_last_keyframe_seconds",lambda x:int((x>0).sum())),
        mean_observed_hold_seconds=("observed_visible_after_last_keyframe_seconds","mean"),
        mean_dwell_hold_seconds=("dwell_after_last_keyframe_seconds","mean")).reset_index()
    write_table(out/"route_terminal_hold_summary",records(regions))
    walkthrough(root, source, out, episodes, values)
    result = {"passed":True, "sealed_files":len(manifest["outputs"]), "masks":len(seen), "dwell_rows":len(held),
              "maximum_absolute_accounting_error":max(errors), "zero_offset_route_checks":len(perturbations)}
    write_json(out/"verification.json",result)
    (out/"README.md").write_text(f"""# Mixed dwell release verification

All {len(seen)} masks and {len(held)} object/policy numerators and denominators
were reconciled. Maximum accounting difference is {max(errors):.3g}. All
{len(perturbations)} zero-offset Route probes reproduce their released baseline.
Source fingerprints, release seals and figure integrity were checked.

The pilot's interpolation holds last supplied geometry and activation up to the
source movie end. This check quantifies contributions from samples evaluated
after each object's last keyframe, including the P2M tail of the annotation
timeline within the actual movie. Table values show the measured contribution
under this hold and leave each original estimate intact.

{table(regions)}

See terminal_geometry_hold.csv or Parquet for every route/object/policy row.

[Complete C0011 learning chronology](figures/participant_chronology.png) and
[longest terminal-tail case](figures/terminal_tail_exception.png) show observed
interval envelopes. The corresponding participant and exception rows retain
the exact recording/interval keys.
""",encoding="utf-8")
    return result


def walkthrough(root, source, out, episodes, values):
    from ip8.visualization.phase4 import setup

    registry = pd.read_parquet(root/"runs/2026-11-16_ismini_rq1_phase5_v1/Strict/episode_registry.parquet")
    person = registry[registry.person_alias=="C0011"].copy().sort_values(["phase","start_us"])
    keys = ["phase","stimulus","recording_alias","recording_id","media_interval_id","start_us","stop_us","samples","parquet_path"]
    rows = person[keys].merge(episodes.reset_index()[["media_interval_id","movie_file",
        "post_movie_rows","source_movie_duration_seconds"]], how="left", on="media_interval_id", validate="one_to_one")
    for policy, df in values.items():
        route = df.xs("Route",level="aoi_name")[["dwell_fraction","local_coverage"]].add_prefix(policy+"_")
        rows = rows.merge(route, how="left", left_on="media_interval_id", right_index=True, validate="one_to_one")
    write_table(out/"C0011_episode_walkthrough",records(rows))
    plt,save = setup(out)
    fig, axes = plt.subplots(2,1,figsize=(11,5))
    for ax, (part, group) in zip(axes,rows.groupby("phase")):
        for j, row in enumerate(group.itertuples()):
            start, stop = row.start_us/1e6,row.stop_us/1e6
            ax.barh(j, stop-start, left=start, color="#3978a8" if pd.notna(row.movie_file) else "#aaaaaa")
        ax.set(yticks=range(len(group)),yticklabels=group.stimulus, xlabel="Native recording-relative seconds",
               title=f"C0011 {part} ({group.recording_alias.iloc[0]})")
    fig.suptitle("Observed learning intervals for C0011. Blue marks Mixed dwell measurements.")
    save(fig,"participant_chronology")
    worst = episodes.sort_values("post_movie_capture_envelope_seconds").tail(1)
    write_table(out/"terminal_tail_exception",records(worst.reset_index()))
    row = worst.iloc[0]
    end = row.source_movie_duration_seconds
    tail = row.post_movie_capture_envelope_seconds
    fig, ax = plt.subplots(figsize=(9,2.6))
    ax.barh(0,end,color="#3978a8",label="Source movie domain")
    ax.barh(0,tail,left=end,color="#c16c36",label="After-movie capture envelope")
    ax.set(yticks=[], xlabel="Nominal movie seconds",
           title=f"{row.recording_alias} {row.stimulus} ({row.post_movie_rows} retained after-movie rows)")
    ax.legend(fontsize=8)
    save(fig,"terminal_tail_exception")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path.cwd()
    out = new_run(root,"ismini","aoi-phase4-verification",args.output)
    try:
        result = audit(root,root/args.source,out)
        finish_run(out,result)
    except Exception as error:
        finish_run(out,{"error":str(error)},"failed")
        raise
    print(result)


if __name__ == "__main__":
    main()
