"""Descriptive support, associations and robustness of the frozen Mixed dwell release."""
from pathlib import Path
import numpy as np
import pandas as pd
from ip8.analysis.event_gate_report import records, table
from ip8.analysis.preparation import write_table
from ip8.io.tables import load_json, write_json
from ip8.provenance.store import fingerprint, sha256
from ip8.visualization.phase4 import COLORS, setup


KEY = "media_interval_id"
POLICIES = ("Strict", "Flexible")
ROUTES = ("P1M", "P2M")
VARIABLES = {
    "MRT40": "MRT (points)", "VSM24": "VSM (points)",
    "turn_recall": "Immediate turn recall (0–7)",
    "rms_spatial_dispersion": "Global RMS", "normalized_grid_entropy": "Grid entropy",
    "temporal_rms_change": "Temporal RMS change", "mean_fixation_duration_ms": "Mean fixation duration (ms)",
    "local_coverage": "Observed / visible time",
}
ELIGIBILITY = {
    "rms_spatial_dispersion": "global_eligible", "normalized_grid_entropy": "global_eligible",
    "temporal_rms_change": "temporal_eligible", "mean_fixation_duration_ms": "fixation_eligible",
}
SCREENS = {
    "observed": lambda d: d.dwell_fraction.notna(),
    "coverage50": lambda d: d.coverage_at_least_50pct,
    "coverage80": lambda d: d.coverage_at_least_80pct,
    "prior_episode_eligible": lambda d: d.prior_episode_eligible,
    "probe_within_5pp": lambda d: d.max_absolute_change.le(.05),
}


def save_table(path, frame):
    write_table(path, records(frame))


def describe(group):
    dwell = group.dwell_fraction.dropna()
    participants = group.loc[group.dwell_fraction.notna(), "person_alias"].nunique()
    return {
        "episodes": len(group), "observed_n": len(dwell), "observed_people": participants,
        "invisible_n": int(group.measurement_status.eq("invisible").sum()),
        "unobserved_n": int(group.measurement_status.eq("unobserved").sum()),
        "zero_n": int(dwell.eq(0).sum()), "one_n": int(dwell.eq(1).sum()),
        "median": dwell.median(), "q25": dwell.quantile(.25), "q75": dwell.quantile(.75),
        "min": dwell.min(), "max": dwell.max(), "median_local_coverage": group.local_coverage.dropna().median(),
        "median_visible_seconds": group.visible_seconds.median(),
        "median_observed_dwell_seconds": group.dwell_seconds.dropna().median(),
        "coverage50_n": int(group.coverage_at_least_50pct.sum()),
        "coverage80_n": int(group.coverage_at_least_80pct.sum()),
    }


def association_rows(route):
    rows = []
    for stimulus, group in route.groupby("stimulus"):
        for age in ["All", *COLORS]:
            cohort = group if age == "All" else group[group.age_group == age]
            for screen, mask in SCREENS.items():
                selected = cohort[mask(cohort)].copy()
                for var in VARIABLES:
                    paired = selected.dropna(subset=["dwell_fraction", var])
                    if var in ELIGIBILITY:
                        paired = paired[paired[ELIGIBILITY[var]]]
                    estimable = (len(paired) >= 3 and paired[var].nunique() > 1 and
                                 paired.dwell_fraction.nunique() > 1)
                    # Average ranks preserve ties in recall and dwell.
                    rho = paired[[var, "dwell_fraction"]].rank().corr().iloc[0,1] if estimable else None
                    rows.append({"stimulus": stimulus, "age_group": age, "screen": screen, "variable": var,
                                 "n_screen": len(selected), "n_pairs": len(paired),
                                 "spearman_rho": rho, "status": "descriptive" if estimable else "insufficient_or_constant"})
    return pd.DataFrame(rows)


def figures(folder, policy, dwell, route, associations):
    plt, save = setup(folder)
    fig, axes = plt.subplots(2, 2, figsize=(13,8))
    for i, (stimulus, group) in enumerate(dwell.groupby("stimulus")):
        names = group.aoi_name.drop_duplicates().tolist()
        axes[i,0].boxplot([group.loc[group.aoi_name == name, "dwell_fraction"].dropna() for name in names],
                          tick_labels=names, showfliers=True)
        axes[i,0].set(title=f"{stimulus} original AOIs", ylabel="Dwell / observed-visible time", ylim=(-.03,1.03))
        axes[i,0].tick_params(axis="x", rotation=65)
        raw = route[route.stimulus == stimulus]
        for age, color in COLORS.items():
            x = raw[raw.age_group == age]
            axes[i,1].hist(x.local_coverage, bins=np.linspace(0,1,11), histtype="step", color=color, label=age)
        axes[i,1].set(title=f"{stimulus} Route coverage", xlabel="Observed / visible time", ylabel="Episodes")
        axes[i,1].legend()
    fig.suptitle(f"{policy} | Route-specific dwell and observation support")
    save(fig, "01_distributions_coverage")
    for stem, fields in [("02_ability_and_recall", list(VARIABLES)[:3]), ("03_existing_metrics", list(VARIABLES)[3:7])]:
        fig, axes = plt.subplots(2,len(fields),figsize=(4*len(fields),7),sharey=True)
        for i, stimulus in enumerate(ROUTES):
            for j, name in enumerate(fields):
                ax = axes[i,j]
                group = route[route.stimulus == stimulus].dropna(subset=[name,"dwell_fraction"])
                if name in ELIGIBILITY:
                    group = group[group[ELIGIBILITY[name]]]
                for age, color in COLORS.items():
                    x = group[group.age_group == age]
                    ax.scatter(x[name],x.dwell_fraction,s=16,alpha=.7,color=color,label=age)
                ax.set(title=f"{stimulus} (n={len(group)})",xlabel=VARIABLES[name],ylim=(-.03,1.03))
                if j == 0:
                    ax.set_ylabel("Route dwell fraction")
        axes[0,0].legend(fontsize=8)
        fig.suptitle(f"{policy} | Within-stimulus descriptive pairs")
        save(fig,stem)
    subset = associations[associations.age_group == "All"]
    fig, axes = plt.subplots(1,2,figsize=(12,5))
    for ax, stimulus in zip(axes, ROUTES):
        pivot = subset[subset.stimulus == stimulus].pivot(index="variable",columns="screen",values="spearman_rho")
        matrix = pivot.reindex(index=list(VARIABLES),columns=list(SCREENS))
        image = ax.imshow(matrix,vmin=-1,vmax=1,cmap="coolwarm")
        ax.set(xticks=range(len(SCREENS)),xticklabels=list(SCREENS),
               yticks=range(len(VARIABLES)),yticklabels=list(VARIABLES.values()),title=stimulus)
        ax.tick_params(axis="x",rotation=45,labelsize=8)
        for (i,j), value in np.ndenumerate(matrix.values):
            ax.text(j,i,f"{value:.2f}" if np.isfinite(value) else "NA",ha="center",va="center",fontsize=8)
    fig.suptitle(f"{policy} | Spearman rho across descriptive support screens")
    save(fig,"04_association_sensitivity")


def run(root, out):
    root, out = Path(root), Path(out)
    paths = {
        "dwell": root/"runs/2026-11-21_ismini_aoi_phase4_v1",
        "recall": root/"runs/2026-11-20_ismini_rq2_performance_v1",
        "metrics": root/"runs/2026-11-19_ismini_rq1_consolidation_v2",
    }
    inputs = {}

    def load(source, relative):
        folder = paths[source]
        path = folder/relative
        manifest = load_json(folder/"run.json")
        actual = fingerprint(path)
        if manifest["status"] != "complete" or manifest["outputs"].get(relative) != actual["sha256"]:
            raise ValueError("Frozen input file fails its source seal")
        inputs[path.relative_to(root).as_posix()] = actual
        return pd.read_parquet(path)

    write_json(out/"protocol.json", {
        "date": "2026-11-21", "primary_region": "Route", "strata": "Stimulus and age",
        "screening": list(SCREENS), "association": "Pairwise descriptive Spearman rho with no significance testing",
        "repeated_people": "One person per stimulus. Cross-route differences are paired by person.",
        "legacy_metrics": "Require the original endpoint-specific eligibility for each redundancy comparison.",
        "object_ids": "Describe all original IDs within stimulus. No inferred homologs or object-wise association search.",
    })
    stability = load("dwell","route_stability.parquet")
    perturb = load("dwell","route_sensitivity.parquet")
    route_views = {}
    for policy in POLICIES:
        folder = out/policy
        folder.mkdir()
        dwell = load("dwell",f"{policy}/dwell.parquet")
        route = dwell[dwell.aoi_name == "Route"].copy()
        if len(dwell) != 2737 or len(route) != 161 or route.duplicated(["person_alias","stimulus"]).any():
            raise ValueError("Invalid Phase 4 grain")
        keys = [KEY,"person_alias","stimulus","age_group"]
        recall = load("recall",f"{policy}/episode_registry.parquet")
        metrics = load("metrics",f"{policy}/all_episode_metric_registry.parquet")
        route = route.merge(recall[keys+["MRT40","VSM24","turn_recall"]],on=keys,validate="one_to_one")
        route = route.merge(metrics[keys+list(ELIGIBILITY)+sorted(set(ELIGIBILITY.values()))],on=keys,validate="one_to_one")
        route = route.merge(stability[stability.policy==policy],on=[KEY,"policy"],validate="one_to_one")
        if len(route)!=161 or route[["MRT40","VSM24","turn_recall"]].isna().any().any():
            raise ValueError("Incomplete person or episode linkage")
        save_table(folder/"route_linked",route)
        distributions = [{"stimulus": s, "aoi_id": obj, "age_group": age, **describe(group)}
                         for (s,obj,age),group in dwell.groupby(["stimulus","aoi_id","age_group"])]
        save_table(folder/"object_distributions",pd.DataFrame(distributions))
        support = []
        for (stimulus,age),group in route.groupby(["stimulus","age_group"]):
            for screen,mask in SCREENS.items():
                x = group[mask(group)]
                support.append({"stimulus": stimulus, "age_group": age, "screen": screen,
                                **describe(x), "median_max_probe_change": x.max_absolute_change.median()})
        support = pd.DataFrame(support)
        save_table(folder/"route_support",support)
        associations = association_rows(route)
        save_table(folder/"associations",associations)
        paired = route[["person_alias","age_group","stimulus","dwell_fraction"]].pivot(
            index=["person_alias","age_group"],columns="stimulus",values="dwell_fraction").reset_index()
        paired["P2M_minus_P1M"] = paired.P2M-paired.P1M
        save_table(folder/"paired_routes",paired)
        probes = perturb[perturb.policy==policy].merge(route[[KEY,"dwell_fraction"]],on=KEY,
                                                       suffixes=("","_nominal"),validate="many_to_one")
        probes["absolute_change"] = abs(probes.dwell_fraction-probes.dwell_fraction_nominal)
        probe_summary = probes.groupby(["stimulus","offset_ms","dx_px","dy_px"]).absolute_change.agg(
            n="count",median="median",maximum="max").reset_index()
        save_table(folder/"probe_summary",probe_summary)
        figures(folder,policy,dwell,route,associations)
        route_views[policy] = route
        (folder/"README.md").write_text(f"""# {policy} Mixed dwell descriptive review

{table(support[support.screen=="observed"][["stimulus","age_group","episodes","median","median_local_coverage","coverage80_n"]])}

[All object distributions](object_distributions.csv), [Route support](route_support.csv),
[descriptive associations](associations.csv), [paired route changes](paired_routes.csv)
and [perturbation summary](probe_summary.csv).

Figures cover [distributions and coverage](figures/01_distributions_coverage.png),
[ability and recall](figures/02_ability_and_recall.png), [legacy metrics](figures/03_existing_metrics.png)
and [association sensitivity](figures/04_association_sensitivity.png). Each includes SVG and PDF.

Screens are descriptive views of the same release. Route is the annotated roadway
region. Other object labels remain specific to each stimulus.
""",encoding="utf-8")
    pairs = route_views["Strict"][[KEY,"person_alias","age_group","stimulus","dwell_fraction","local_coverage"]].merge(
        route_views["Flexible"][[KEY,"person_alias","age_group","stimulus","dwell_fraction","local_coverage"]],
        on=[KEY,"person_alias","age_group","stimulus"],suffixes=("_strict","_flexible"),validate="one_to_one")
    pairs["dwell_delta"] = pairs.dwell_fraction_flexible-pairs.dwell_fraction_strict
    pairs["coverage_delta"] = pairs.local_coverage_flexible-pairs.local_coverage_strict
    save_table(out/"paired_policy_comparison",pairs)
    plt,save = setup(out)
    fig,axes = plt.subplots(2,2,figsize=(11,7),sharex="col",sharey="col")
    for i,stimulus in enumerate(ROUTES):
        local = pairs[pairs.stimulus==stimulus]
        for age,color in COLORS.items():
            x = local[local.age_group==age]
            axes[i,0].scatter(x.dwell_fraction_strict,x.dwell_fraction_flexible,s=15,alpha=.6,color=color,label=age)
            axes[i,1].scatter(x.coverage_delta,x.dwell_delta,s=15,alpha=.6,color=color)
        axes[i,0].plot([0,1],[0,1],color="gray")
        axes[i,0].set(title=stimulus,xlabel="Strict Route dwell",ylabel="Flexible Route dwell",xlim=(-.03,1.03),ylim=(-.03,1.03))
        axes[i,0].legend()
        axes[i,1].axhline(0,color="gray")
        axes[i,1].set(xlabel="Flexible minus Strict coverage",ylabel="Flexible minus Strict dwell")
    fig.suptitle("Same episodes under both validity policies")
    save(fig,"paired_policy_comparison")
    if len(pairs)!=161 or not all(fingerprint(root/p)==v for p,v in inputs.items()):
        raise ValueError("Policy pairing or frozen source integrity failed")
    write_json(out/"inputs.json",inputs)
    summary = {"episodes_per_policy": len(pairs), "people": int(pairs.person_alias.nunique()),
               "median_absolute_policy_change": float(pairs.dwell_delta.abs().median()),
               "max_absolute_policy_change": float(pairs.dwell_delta.abs().max())}
    write_json(out/"summary.json",summary)
    (out/"README.md").write_text("""# Ismini Phase 5 Mixed AOI Dwell Time

See the [scientific report](../../docs/analysis/ismini_aoi_phase5.md) and the parallel
[Strict](Strict/README.md) and [Flexible](Flexible/README.md) reports.
The [paired comparison](figures/paired_policy_comparison.png) uses the same 161 episodes.

The protocol lists the descriptive screens and analysis units. The saved source
fingerprints identify the frozen Phase 4, recall and legacy-metric inputs.
Use the paired CSV and Parquet tables for further review.

Reproduce with `.venv/Scripts/python.exe -B -m ip8 ismini-aoi-phase5 --output runs/NEW_aoi_phase5`.
""",encoding="utf-8")
    return summary
