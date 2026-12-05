"""Per-stimulus fractional response models and support-aware age contrasts."""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy.spatial import Delaunay, QhullError
from scipy.special import expit
from scipy.stats import t as student
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from ip8.analysis.event_gate_report import records, table
from ip8.analysis.preparation import write_table
from ip8.io.tables import load_json, write_json
from ip8.provenance.store import fingerprint, sha256
from ip8.visualization.phase4 import setup


TERMS = {
    "RQ1": ["age","MRT","VSM"],
    "RQ2_ability": ["age_at_shared_ability"],
    "RQ2_recall": ["age_at_shared_recall"],
}


def overlap(data, question):
    if question == "RQ1":
        return np.ones(len(data),bool), ""
    age = data.age.to_numpy()
    if question == "RQ2_recall":
        score = data.turn_recall.to_numpy()
        shared = [int(s) for s in np.unique(score)
                  if min(np.sum((score==s)&(age==a)) for a in [0,1])>=3]
        return np.isin(score,shared), ",".join(map(str,shared))
    xy = data[["MRT40","VSM24"]].to_numpy()
    mask = np.ones(len(xy),bool)
    for a in [0,1]:
        points = xy[age==a]
        if len(points)<3:
            return np.zeros(len(xy),bool), "0 shared profiles"
        near = np.max(abs(xy[:,None,:]-points[None,:,:]),axis=2)<=2
        try:
            inside = Delaunay(points).find_simplex(xy,tol=1e-9)>=0
        except QhullError:
            inside = np.zeros(len(xy),bool)
        mask &= (near.sum(axis=1)>=3)&inside
    return mask, f"{len(np.unique(xy[mask],axis=0))} shared observed profiles"


def design(data, question):
    age = data.age.to_numpy(float)
    mrt,vsm,recall = [data[k].to_numpy(float) for k in ["mrt_z","vsm_z","recall_center"]]
    cols = [np.ones(len(data)),age,data.local_coverage.to_numpy(float)-.8,
            (data.phase=="Part2").astype(float).to_numpy(),
            data.observed_block_position.to_numpy(float)-2]
    if question in ["RQ1","RQ2_ability"]:
        cols.extend([mrt,vsm])
        if question=="RQ2_ability":
            cols.extend([age*mrt,age*vsm])
    else:
        cols.extend([recall,age*recall])
    return np.column_stack(cols)


def fit(data, question, cfg, target=None):
    support, profile = overlap(data,question)
    data = data.iloc[np.flatnonzero(support)]
    y = data.dwell_fraction.to_numpy(float)
    zeros, ones = int((y==0).sum()), int((y==1).sum())
    n_y, n_o = int((data.age==0).sum()), int((data.age==1).sum())
    result = {"n":len(data),"younger_n":n_y,"older_n":n_o,"zero_n":zeros,"one_n":ones,
              "shared_support":profile}
    if min(n_y,n_o)<cfg["minimum_per_age"]:
        return result, "insufficient_age_support", data
    if len(np.unique(y))<3 or pd.Series(y).value_counts().iloc[0]>len(y)-cfg["minimum_nonboundary_variation"]:
        return result,"insufficient_outcome_variation",data
    x = design(data,question)
    n,p = x.shape
    if n<=p+4 or np.linalg.matrix_rank(x)!=p:
        return result,"rank_or_residual_df",data
    try:
        with warnings.catch_warnings(record=True) as logs:
            warnings.simplefilter("always")
            model = sm.GLM(y,x,family=sm.families.Binomial()).fit(maxiter=100)
        mu = expit(x@model.params)
        weights = mu*(1-mu)
        bread = np.linalg.inv(x.T@(weights[:,None]*x))
        leverage = weights*np.sum((x@bread)*x,axis=1)
        result.update({"iterations":int(model.fit_history["iteration"]),"max_leverage":float(leverage.max()),
                       "condition_number":float(np.linalg.cond(x)),
                       "warnings":" | ".join(dict.fromkeys(str(w.message) for w in logs))})
        if (not model.converged or not np.isfinite(model.params).all() or leverage.max()>=.98 or
            np.min(weights)<1e-8 or np.linalg.cond(x)>1e5 or logs):
            return result,"unstable_fit",data
        scores=x*((y-mu)/(1-leverage))[:,None]
        covariance=bread@(scores.T@scores)@bread
        if not np.isfinite(covariance).all():
            return result,"nonfinite_covariance",data
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
        return {**result,"warnings":str(error)},"fit_error",data
    # Standardize to a fixed covariate population for matched perturbation fits.
    population = data if target is None else target
    comparisons = {}
    for contrast in TERMS[question]:
        low, high = population.copy(),population.copy()
        if contrast.startswith("age"):
            low["age"], high["age"] = 0,1
        else:
            col = {"MRT":"mrt_z","VSM":"vsm_z"}[contrast]
            low[col],high[col] = population[col]-.5,population[col]+.5
        a,b=design(low,question),design(high,question)
        p0,p1=expit(a@model.params),expit(b@model.params)
        grad=(b*(p1*(1-p1))[:,None]-a*(p0*(1-p0))[:,None]).mean(axis=0)
        effect=float((p1-p0).mean())*100
        se=float(np.sqrt(max(0,grad@covariance@grad)))*100
        if se<=0 or not np.isfinite(se):
            return result,"undefined_contrast_uncertainty",data
        crit=student.ppf(.975,n-p)
        comparisons[contrast] = {"effect_pp":effect,"se_pp":se,"lower_95_pp":effect-crit*se,
                                 "upper_95_pp":effect+crit*se,"p_value":float(2*student.sf(abs(effect/se),n-p))}
    result["contrasts"] = comparisons
    return result,"estimated",data


def fit_rows(base, metadata, cfg, target=None):
    rows = []
    for question, terms in TERMS.items():
        fitted,status,_ = fit(base,question,cfg,None if target is None else target[question])
        contrasts = fitted.pop("contrasts",{})
        for term in terms:
            rows.append({**metadata,"question":question,"contrast":term,"status":status,
                         **fitted,**contrasts.get(term,{})})
    return rows


def run(root, out, cfg, measurement):
    inputs = {}

    def read(folder,name):
        path=folder/name
        actual=fingerprint(path)
        manifest=load_json(folder/"run.json")
        if manifest["status"]!="complete" or manifest["outputs"].get(name)!=actual["sha256"]:
            raise ValueError(f"Invalid source seal for {name}")
        inputs[path.relative_to(root).as_posix()]=actual
        return pd.read_parquet(path)

    all_values=read(measurement,"all_perturbations.parquet")
    keys=["media_interval_id","stimulus"]
    scores=read(root/cfg["scores"],"Strict/episode_registry.parquet")
    score_cols=keys+["person_alias","age_group","MRT40","VSM24","turn_recall","phase","observed_block_position"]
    scores=scores[score_cols]
    scores["age"]=(scores.age_group=="Older").astype(int)
    # Score scaling uses the full frozen Ismini cohort once for every model.
    people=scores.drop_duplicates("person_alias")
    raw={"mrt_z":"MRT40","vsm_z":"VSM24"}
    scale={k:{"mean":float(people[v].mean()),"sd":float(people[v].std(ddof=1))} for k,v in raw.items()}
    for k,v in raw.items():
        scores[k]=(scores[v]-scale[k]["mean"])/scale[k]["sd"]
    scores["recall_center"]=scores.turn_recall-4
    write_json(out/"score_scaling.json",scale)
    joined=all_values.merge(scores,on=keys,validate="many_to_one")
    if len(joined)!=len(all_values):
        raise ValueError("Incomplete outcome linkage")
    nominal=joined.query("shift_us==0 and dx_px==0 and dy_px==0")
    stability=(joined.merge(nominal[["media_interval_id","aoi_id","policy","dwell_fraction"]],
        on=["media_interval_id","aoi_id","policy"],suffixes=("","_nominal"),validate="many_to_one")
        .assign(abs_change=lambda d:abs(d.dwell_fraction-d.dwell_fraction_nominal)))
    sensitivity=stability.groupby(["media_interval_id","aoi_id","policy"]).agg(
        max_change=("abs_change","max"),probe_count=("dwell_fraction","count")).reset_index()
    nominal=nominal.merge(sensitivity,on=["media_interval_id","aoi_id","policy"],validate="one_to_one")
    nominal["local_coverage"]=nominal.observed_visible_seconds/nominal.visible_seconds.replace(0,np.nan)
    nominal["technical_base"]=(nominal.visible_seconds>=cfg["minimum_visible_seconds"]) & (
        nominal.observed_visible_seconds>=cfg["minimum_observed_seconds"]) & (nominal.local_coverage>=cfg["coverage"])
    write_table(out/"episode_support",records(nominal))
    results=[]
    audit=[]
    for (policy,aoi), group in nominal.groupby(["policy","aoi_id"]):
        if group.person_alias.duplicated().any():
            raise ValueError("Model would repeat participant within AOI")
        base=group[group.technical_base]
        meta={"policy":policy,"aoi_id":aoi,"stimulus":group.stimulus.iloc[0],"family":group.family.iloc[0]}
        for age, part in group.groupby("age_group"):
            robust=part.max_change.le(cfg["stability_pp"]/100)&part.probe_count.eq(9)
            audit.append({**meta,"age_group":age,"episodes":len(part),"visible":int(part.visible_seconds.gt(0).sum()),
                          "defined":int(part.dwell_fraction.notna().sum()),"primary_n":int(part.technical_base.sum()),
                          "coverage80_n":int((part.technical_base&part.local_coverage.ge(.8)).sum()),
                          "stable_primary_n":int((part.technical_base&robust).sum()),
                          "median_max_probe_change_pp":100*part.max_change.dropna().median()})
        for scenario, subset in [("primary",base),("coverage80",base[base.local_coverage>=cfg["sensitivity_coverage"]]),
                                 ("stable",base[base.max_change.le(cfg["stability_pp"]/100)&base.probe_count.eq(9)])]:
            results += fit_rows(subset,{**meta,"scenario":scenario},cfg)
        # Probe effects use the same people, nominal quality covariates and target profiles.
        matched=base[base.probe_count.eq(9)]
        populations={q:matched.iloc[np.flatnonzero(overlap(matched,q)[0])] for q in TERMS}
        results += fit_rows(matched,{**meta,"scenario":"probe_matched_nominal"},cfg,populations)
        pre=joined[(joined.policy==policy)&(joined.aoi_id==aoi)]
        for (shift,dx,dy), variant in pre.groupby(["shift_us","dx_px","dy_px"]):
            if shift==dx==dy==0:
                continue
            merged=matched.drop(columns="dwell_fraction").merge(variant[["media_interval_id","dwell_fraction"]],
                on="media_interval_id",validate="one_to_one")
            if len(merged)!=len(matched):
                raise ValueError("Perturbation changed matched cohort")
            results += fit_rows(merged,{**meta,"scenario":f"probe_{shift}us_{dx}x_{dy}y"},cfg,populations)
    models=pd.DataFrame(results)
    for _, idx in models.query("scenario=='primary'").groupby(["policy","family","contrast"]).groups.items():
        p=models.loc[idx,"p_value"].fillna(1).to_numpy()
        for k, method in [("q_BH","fdr_bh"),("q_BY","fdr_by")]:
            adj=multipletests(p,method=method)[1]
            models.loc[idx,k]=np.where(models.loc[idx,"status"].eq("estimated"),adj,np.nan)
    audit=pd.DataFrame(audit)
    write_table(out/"support_by_age",records(audit))
    write_table(out/"all_contrasts",records(models))
    for policy in ["Strict","Flexible"]:
        folder=out/policy
        folder.mkdir()
        local=models[models.policy==policy]
        write_table(folder/"primary_contrasts",records(local[local.scenario=="primary"]))
        write_table(folder/"sensitivity_contrasts",records(local[local.scenario!="primary"]))
        support=audit[audit.policy==policy]
        write_table(folder/"support",records(support))
        plot(folder,policy,local)
        plot_support(folder,policy,support)
        count=(local[local.scenario=="primary"].groupby(["family","contrast","status"])
               .size().rename("regions").reset_index())
        links="\n".join(f"- [{term}](figures/{term}.png)" for terms in TERMS.values() for term in terms)
        (folder/"README.md").write_text(f"""# {policy} Mixed AOI contrasts

{table(count)}

[Primary effects, intervals and q-values](primary_contrasts.csv),
[sensitivity fits](sensitivity_contrasts.csv) and [age-group support](support.csv).
The tables retain explicit status for every planned region and contrast.

{links}
- [Support by age](figures/support_by_age.png)

Each figure also has SVG and PDF versions. Intervals are pointwise.
""",encoding="utf-8")
    comparison=models[models.scenario=="primary"].pivot(index=["aoi_id","family","contrast"],columns="policy",
                                                        values="effect_pp").reset_index()
    comparison["Flexible_minus_Strict_pp"]=comparison.Flexible-comparison.Strict
    write_table(out/"policy_comparison",records(comparison))
    plot_policy_comparison(out,comparison)
    probes=models[models.scenario.str.startswith("probe_")&models.scenario.ne("probe_matched_nominal")]
    pkeys=["policy","aoi_id","contrast"]
    reference=models[models.scenario.eq("probe_matched_nominal")][pkeys+["effect_pp"]]
    probes=probes.merge(reference,on=pkeys,suffixes=("","_nominal"),validate="many_to_one")
    probes["abs_delta_pp"]=abs(probes.effect_pp-probes.effect_pp_nominal)
    ranges=probes.groupby(pkeys).agg(estimated_probes=("effect_pp","count"),max_abs_delta_pp=("abs_delta_pp","max"),
                                    min_effect_pp=("effect_pp","min"),max_effect_pp=("effect_pp","max")).reset_index()
    write_table(out/"probe_effect_ranges",records(ranges))
    if not all(fingerprint(root/p)==old for p,old in inputs.items()):
        raise ValueError("Source fingerprint changed")
    write_json(out/"inputs.json",inputs)
    summary={}
    for policy,local in models.query("scenario=='primary'").groupby("policy"):
        summary[policy]={"estimated":int(local.status.eq("estimated").sum()),
                         "planned":len(local),"BH_below_005":int(local.q_BH.lt(.05).sum()),
                         "BY_below_005":int(local.q_BY.lt(.05).sum())}
    write_json(out/"summary.json",summary)
    (out/"README.md").write_text("""# Ismini Phase 6 Mixed AOI dwell results

- [Scientific report](../../docs/analysis/ismini_aoi_phase6.md)
- [Strict](Strict/README.md) and [Flexible](Flexible/README.md)
- [Primary effect comparison](figures/policy_comparison.png)
- [Episode-level support](episode_support.csv) and [all fits](all_contrasts.csv)
- [Measurement perturbation effect ranges](probe_effect_ranges.csv)

Run protocol, sealed input fingerprints and paired CSV/Parquet tables are
provided for reproducibility. Expect different person sets by object and
contrast because visibility, observed time and score overlap vary.
""",encoding="utf-8")
    return summary


def plot(folder,policy,models):
    plt,save=setup(folder)
    for contrast in [c for terms in TERMS.values() for c in terms]:
        selected=models[(models.scenario=="primary")&(models.contrast==contrast)]
        fig,axes=plt.subplots(1,2,figsize=(13,8))
        for ax,(stimulus,part) in zip(axes,selected.groupby("stimulus")):
            part=part.sort_values("aoi_id").reset_index(drop=True)
            ok=part.status=="estimated"
            color=np.where(part.q_BH.lt(.05),"#b15728","#3978a8")
            for j,row in part[ok].iterrows():
                ax.plot([row.lower_95_pp,row.upper_95_pp],[j,j],color=color[j])
                ax.scatter(row.effect_pp,j,color=color[j],s=14)
            ax.set(yticks=range(len(part)),yticklabels=part.aoi_id.str.split(":").str[-1],
                   xlabel="Marginal dwell difference (percentage points)",title=stimulus,xlim=None)
            for j in part.index[~ok]:
                ax.text(.02,j,"Insufficient support or invalid fit",transform=ax.get_yaxis_transform(),
                        color="gray",fontsize=7,va="center")
            ax.axvline(0,color="gray",lw=.8)
        fig.suptitle(f"{policy} | {contrast} | Pointwise 95% intervals")
        save(fig,contrast)


def plot_support(folder,policy,support):
    plt,save=setup(folder)
    fig,axes=plt.subplots(1,2,figsize=(13,8))
    for ax,(stimulus,group) in zip(axes,support.groupby("stimulus")):
        names=sorted(group.aoi_id.unique())
        y=np.arange(len(names))
        for j,(age,color) in enumerate([("Younger","#3978a8"),("Older","#c16c36")]):
            part=group[group.age_group==age].set_index("aoi_id").reindex(names)
            ax.barh(y+(.17 if j else -.17),part.primary_n,height=.31,color=color,label=age)
            ax.scatter(part.stable_primary_n,y+(.17 if j else -.17),marker="|",color="black",s=42)
        ax.axvline(8,color="gray",linestyle="--",lw=1)
        ax.set(yticks=y,yticklabels=[name.split(":")[-1] for name in names],
               xlim=(0,44),xlabel="People with local measurement support",title=stimulus)
        ax.legend()
    fig.suptitle(f"{policy} | Bars show primary support. Black marks show probe-stable support.")
    save(fig,"support_by_age")


def plot_policy_comparison(out,comparison):
    plt,save=setup(out)
    fig,axes=plt.subplots(2,3,figsize=(13,8))
    for ax,(contrast,part) in zip(axes.flat,comparison.groupby("contrast")):
        paired=part.dropna(subset=["Strict","Flexible"])
        if len(paired):
            extent=max(1.,float(paired[["Strict","Flexible"]].abs().to_numpy().max()))*1.1
            ax.plot([-extent,extent],[-extent,extent],color="gray",lw=.7)
            for stimulus,color in [("P1M","#3978a8"),("P2M","#c16c36")]:
                points=paired[paired.aoi_id.str.startswith(stimulus+":")]
                ax.scatter(points.Strict,points.Flexible,s=20,color=color,label=stimulus)
            ax.set(xlim=(-extent,extent),ylim=(-extent,extent))
        ax.set(xlabel="Strict (pp)",ylabel="Flexible (pp)",title=f"{contrast} (n={len(paired)} regions)")
    axes.flat[-1].axis("off")
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("Matched region contrasts across policies. Support can differ.")
    save(fig,"policy_comparison")
