"""Score-only matching and exploratory paired Mixed AOI dwell contrasts."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.stats import t
from statsmodels.stats.multitest import multipletests
from ip8.analysis.event_gate_report import records
from ip8.analysis.preparation import write_table
from ip8.io.tables import load_json, write_json
from ip8.provenance.store import fingerprint
from ip8.visualization.phase4 import setup


def matching(people):
    cols = ["MRT40", "VSM24"]
    younger, older = [people[people.age_group == age].sort_values("person_alias").reset_index(drop=True)
                      for age in ["Younger", "Older"]]
    gaps = younger[cols].to_numpy()[:, None, :] - older[cols].to_numpy()[None, :, :]
    distance = np.linalg.norm(gaps / people[cols].std(ddof=1).to_numpy(), axis=2)
    rows = []
    for tolerance in [1, 2, 3]:
        allowed = abs(gaps).max(axis=2) <= tolerance
        penalty = (len(younger)+1)*(distance.max()+1)
        costs = np.where(allowed, distance, 2*penalty)
        source, target = linear_sum_assignment(np.column_stack([costs, np.full((len(younger),len(younger)),penalty)]))
        selected = [(i,j) for i,j in zip(source,target) if j < len(older)]
        count = int((maximum_bipartite_matching(csr_matrix(allowed),perm_type="column") >= 0).sum())
        if count != len(selected) or count != {1:9,2:12,3:16}[tolerance]:
            raise ValueError("Feasibility match count did not reproduce")
        for number, (i,j) in enumerate(selected,1):
            y, o = younger.iloc[i],older.iloc[j]
            rows.append(dict(tolerance=tolerance,pair=f"{tolerance}-{number:02d}",
                             younger=y.person_alias,older=o.person_alias,
                             younger_mrt=y.MRT40,older_mrt=o.MRT40,younger_vsm=y.VSM24,older_vsm=o.VSM24,
                             gap_mrt=float(gaps[i,j,0]),gap_vsm=float(gaps[i,j,1]),
                             distance=float(distance[i,j])))
    return pd.DataFrame(rows)


def paired_statistics(differences):
    x = np.asarray(differences,float)
    n = len(x)
    result = dict(n=n,effect_pp=float(x.mean()) if n else None,
                  median_pp=float(np.median(x)) if n else None,
                  lower_95_pp=None,upper_95_pp=None,p_flip=None,
                  status="no_pairs" if not n else "descriptive_only")
    if n < 3:
        return result
    # Pair-level uncertainty with no weighting by native sample count.
    sd = x.std(ddof=1)
    if sd <= 1e-12:
        return {**result,"status":"constant_differences"}
    half = float(t.ppf(.975,n-1)*sd/np.sqrt(n))
    assignments = np.arange(2**n, dtype=np.uint32)[:,None]
    signs = 1 - 2*((assignments >> np.arange(n,dtype=np.uint32))&1).astype(np.int8)
    tails = abs(signs@x) >= abs(x.sum())-1e-10
    return {**result,"status":"estimated",
            "lower_95_pp":float(x.mean()-half),"upper_95_pp":float(x.mean()+half),
            "p_flip":float(tails.mean())}


def save(path, data):
    write_table(path,records(data))


def analyse(support, pairs):
    output, ledger = [], []
    for (policy,aoi), group in support.groupby(["policy","aoi_id"]):
        group = group.set_index("person_alias")
        if not group.index.is_unique:
            raise ValueError("Expected one observation per person and AOI")
        for tolerance, candidate in pairs.groupby("tolerance"):
            differences = []
            for pair in candidate.itertuples():
                def inspect(alias):
                    if alias not in group.index:
                        return False, "no_episode", None, None
                    row = group.loc[alias]
                    eligible = bool(row.technical_base)
                    reason = ("included" if eligible else "invisible" if row.visible_seconds<=0 else
                              "unobserved" if row.observed_visible_seconds<=0 else
                              "less_than_one_second" if min(row.visible_seconds,row.observed_visible_seconds)<1 else
                              "local_coverage_below_50pct")
                    return eligible,reason,row.dwell_fraction,row.local_coverage
                y,o = inspect(pair.younger),inspect(pair.older)
                both = y[0] and o[0]
                delta = float(100*(o[2]-y[2])) if both else None
                if both:
                    differences.append(delta)
                ledger.append(dict(policy=policy,aoi_id=aoi,stimulus=group.stimulus.iloc[0],
                                   tolerance=tolerance,pair=pair.pair,younger=pair.younger,older=pair.older,
                                   younger_status=y[1],older_status=o[1],younger_fraction=y[2],older_fraction=o[2],
                                   younger_coverage=y[3],older_coverage=o[3],included=both,difference_pp=delta))
            output.append(dict(policy=policy,aoi_id=aoi,stimulus=group.stimulus.iloc[0],
                               family=group.family.iloc[0],tolerance=tolerance,global_pairs=len(candidate),
                               **paired_statistics(differences)))
    results = pd.DataFrame(output)
    for _,idx in results.groupby(["policy","tolerance","family"]).groups.items():
        p = results.loc[idx,"p_flip"]
        for col,method in [("q_BH","fdr_bh"),("q_BY","fdr_by")]:
            q = multipletests(p.fillna(1),method=method)[1]
            results.loc[idx,col] = np.where(p.notna(),q,np.nan)
    return results,pd.DataFrame(ledger)


def figures(out, results, ledger, pairs):
    plt,save = setup(out)
    fig, axes = plt.subplots(1,3,figsize=(13,4),sharex=True,sharey=True)
    for tolerance,ax in zip([1,2,3],axes):
        for row in pairs[pairs.tolerance==tolerance].itertuples():
            ax.plot([row.younger_mrt,row.older_mrt],[row.younger_vsm,row.older_vsm],color="#777777",lw=.8)
            ax.scatter(row.younger_mrt,row.younger_vsm,color="#3978a8",s=28)
            ax.scatter(row.older_mrt,row.older_vsm,facecolors="none",edgecolors="#c16c36",s=55)
        ax.set(title=f"±{tolerance} points on each test",xlabel="MRT")
    axes[0].set_ylabel("VSM")
    fig.suptitle("Fixed score pairs | Younger filled blue, Older outlined orange")
    save(fig,"01_score_pairs")
    for stimulus in ["P1M","P2M"]:
        local=ledger[(ledger.tolerance==2)&(ledger.stimulus==stimulus)&ledger.included]
        region_order=sorted(results[results.stimulus==stimulus].aoi_id.unique())
        pair_order=pairs.loc[pairs.tolerance==2,"pair"].tolist()
        fig,axes=plt.subplots(1,2,figsize=(14,8),sharey=True)
        for ax,policy in zip(axes,["Strict","Flexible"]):
            subset=local[local.policy==policy]
            grid=subset.pivot(index="aoi_id",columns="pair",values="difference_pp").reindex(
                index=region_order,columns=pair_order)
            image=ax.imshow(grid.to_numpy(),aspect="auto",vmin=-100,vmax=100,cmap="RdBu_r")
            ax.set(xticks=range(len(pair_order)),xticklabels=pair_order,yticks=range(len(region_order)),
                   yticklabels=[x.split(":")[1] for x in region_order],xlabel="Fixed pair ID",title=policy)
            ax.tick_params(axis="x",rotation=45)
            for (i,j),x in np.ndenumerate(grid.to_numpy()):
                if np.isfinite(x):
                    ax.text(j,i,f"{x:.0f}",ha="center",va="center",fontsize=7)
        fig.colorbar(image,ax=axes[-1],label="Older − Younger dwell (percentage points)")
        fig.suptitle(f"{stimulus} | Each cell is one paired difference. Blank cells lacked paired quality.")
        save(fig,f"02_{stimulus}_pair_differences")
        fig,axes=plt.subplots(1,2,figsize=(13,8),sharey=True)
        for ax,policy in zip(axes,["Strict","Flexible"]):
            shown=results[(results.policy==policy)&(results.stimulus==stimulus)&(results.tolerance==2)].set_index("aoi_id")
            for i,region in enumerate(region_order):
                row=shown.loc[region]
                if pd.notna(row.lower_95_pp):
                    ax.plot([row.lower_95_pp,row.upper_95_pp],[i,i],color="#3978a8")
                if pd.notna(row.effect_pp):
                    ax.scatter(row.effect_pp,i,s=20,color="#3978a8")
                ax.text(.99,i,f"n={row.n}",transform=ax.get_yaxis_transform(),va="center",ha="right",fontsize=8)
            ax.axvline(0,color="#888888",lw=.8)
            ax.set(yticks=range(len(region_order)),yticklabels=[x.split(":")[1] for x in region_order],
                   ylim=(-.6,len(region_order)-.4),xlim=(-100,100),title=policy,xlabel="Mean paired difference (pp)")
        fig.suptitle(f"{stimulus} | ±2 points | Pointwise 95% paired t intervals")
        save(fig,f"03_{stimulus}_effects")


def run(root,out):
    frozen=root/"runs/2026-11-21_ismini_aoi_phase6_v1"
    path=frozen/"episode_support.parquet"
    manifest=load_json(frozen/"run.json")
    fp=fingerprint(path)
    if manifest["status"]!="complete" or manifest["outputs"]["episode_support.parquet"]!=fp["sha256"]:
        raise ValueError("Frozen Phase 6 input failed verification")
    write_json(out/"protocol.json",{"primary_tolerance":2,"sensitivity_tolerances":[1,3],
        "matching":"Maximize unique pairs then minimize total standardized Euclidean distance. Sort by alias before assignment.",
        "outcome":"Older minus Younger dwell percentage points. Use inherited technical_base on both participants.",
        "uncertainty":"Pointwise 95% paired t intervals and exhaustive sign-flip mean tests, conditional on matching and symmetry.",
        "multiplicity":"BH and BY by policy, caliper and region family across both routes. Unestimated planned tests contribute p=1.",
        "minimum_pairs_for_interval_and_test":3})
    support=pd.read_parquet(path)
    people=support[["person_alias","age_group","MRT40","VSM24"]].drop_duplicates()
    if len(people)!=81 or not people.person_alias.is_unique or people.isna().any().any():
        raise ValueError("Unexpected unique score cohort")
    pairs=matching(people)
    primary=pairs[pairs.tolerance==2]
    expected=[("C0040","C0012"),("C0042","C0030"),("C0043","C0004"),("C0051","C0021"),
              ("C0057","C0034"),("C0058","C0023"),("C0060","C0018"),("C0061","C0011"),
              ("C0064","C0025"),("C0070","C0036"),("C0071","C0016"),("C0076","C0020")]
    if list(zip(primary.younger,primary.older))!=expected:
        raise ValueError("Primary pairs differ from the reviewed feasibility assignment")
    results,ledger=analyse(support,pairs)
    if len(results)!=216 or len(ledger)!=36*2*37:
        raise ValueError("Incomplete result inventory")
    checked=ledger[ledger.included].groupby(["policy","tolerance","aoi_id"]).difference_pp.agg(["size","mean"])
    observed=results[results.n>0].set_index(["policy","tolerance","aoi_id"]).loc[checked.index]
    if not np.array_equal(checked["size"],observed.n) or not np.allclose(checked["mean"],observed.effect_pp,atol=1e-12):
        raise ValueError("Pair-level accounting mismatch")
    save(out/"matched_pairs",pairs)
    save(out/"pair_audit",ledger)
    save(out/"contrasts",results)
    primary_cells=ledger[(ledger.tolerance==2)&ledger.included].pivot(index=["aoi_id","pair"],columns="policy",values="difference_pp")
    common=primary_cells.dropna()
    comparison=common.assign(flexible_minus_strict=common.Flexible-common.Strict).reset_index()
    save(out/"same_pair_policy_comparison",comparison)
    figures(out,results,ledger,pairs)
    if fingerprint(path)!=fp:
        raise ValueError("Frozen Phase 6 support changed")
    write_json(out/"source.json",{path.relative_to(root).as_posix():fp})
    summary=dict(pairs_by_tolerance={str(k):int(v) for k,v in pairs.groupby("tolerance").size().items()},
                 contrast_rows=len(results),pair_rows=len(ledger),common_primary_cells=len(common))
    write_json(out/"summary.json",summary)
    (out/"README.md").write_text("""# Phase 6 RQ2 matched ability extension

- [Scientific report](../../docs/analysis/ismini_aoi_phase6_matched.md)
- [Fixed matches and score distances](matched_pairs.csv)
- [Pair-level quality and dwell ledger](pair_audit.csv)
- [All effects, intervals and multiplicity adjustments](contrasts.csv)
- [Strict/Flexible differences for the same pairs](same_pair_policy_comparison.csv)
- [Score matches](figures/01_score_pairs.png)
- [P1M paired differences](figures/02_P1M_pair_differences.png) and [effects](figures/03_P1M_effects.png)
- [P2M paired differences](figures/02_P2M_pair_differences.png) and [effects](figures/03_P2M_effects.png)

Tables also have Parquet versions and figures have SVG and PDF versions.
""",encoding="utf-8")
    return summary
