"""Verify the complete family, sensitivity coverage and output seals."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from ip8.io.tables import load_json, write_json
from ip8.provenance.store import fingerprint, sha256, finish_run, new_run


def run(root, source, measurement):
    manifests = [load_json(folder/"run.json") for folder in (source,measurement)]
    for folder, manifest in zip((source,measurement),manifests):
        if manifest["status"] != "complete":
            raise ValueError("Expected a completed sealed run")
        for name, expected in manifest["outputs"].items():
            if sha256(folder/name) != expected:
                raise ValueError(f"Output seal mismatch in {name}")
    for path in [source/"inputs.json",measurement/"measurement_inputs.json"]:
        if any(fingerprint(root/name)!=fp for name,fp in load_json(path).items()):
            raise ValueError("Input fingerprint mismatch")
    effects = pd.read_parquet(source/"all_contrasts.parquet")
    states=["policy","aoi_id","contrast","scenario"]
    if effects.duplicated(states).any() or len(effects)!=2*36*5*12:
        raise ValueError("Unexpected contrast inventory")
    primary=effects[effects.scenario=="primary"]
    estimated=effects[effects.status=="estimated"]
    if not (estimated[["younger_n","older_n"]]>=8).all().all():
        raise ValueError("Fit lacks age support")
    if not (estimated.n==estimated.younger_n+estimated.older_n).all():
        raise ValueError("Participant count mismatch")
    if (estimated.lower_95_pp>estimated.effect_pp).any() or (estimated.upper_95_pp<estimated.effect_pp).any():
        raise ValueError("Invalid effect interval")
    if primary[primary.aoi_id=="P1M:B4"].status.eq("estimated").any():
        raise ValueError("Invisible AOI should have unsupported status")
    max_error=0.
    for _,group in primary.groupby(["policy","family","contrast"]):
        p=group.p_value.fillna(1).to_numpy()
        order=np.argsort(p)
        m=len(p)
        ranks=np.arange(1,m+1)
        for column, factor in [("q_BH",1),("q_BY",np.sum(1/ranks))]:
            sorted_q=np.minimum(1,np.minimum.accumulate((m*factor*p[order]/ranks)[::-1])[::-1])
            check=np.empty(m)
            check[order]=sorted_q
            mask=group.status.eq("estimated").to_numpy()
            if mask.any():
                max_error=max(max_error,float(np.max(abs(check[mask]-group.loc[mask,column]))))
    if max_error>1e-12:
        raise ValueError("Independent multiplicity reproduction failed")
    reference=effects[effects.scenario=="probe_matched_nominal"].set_index(states[:-1])
    for _, probe in effects[effects.scenario.str.startswith("probe_")&
                            effects.scenario.ne("probe_matched_nominal")].groupby("scenario"):
        probe=probe.set_index(states[:-1]).reindex(reference.index)
        if not probe[["n","younger_n","older_n"]].equals(reference[["n","younger_n","older_n"]]):
            raise ValueError("Perturbation comparison is not on common membership")
    pngs=list(source.rglob("*.png"))
    for path in pngs:
        with Image.open(path) as img:
            img.verify()
    return {"planned_rows":len(effects),"estimated_rows":len(estimated),
            "max_independent_fdr_error":max_error,"figure_pngs":len(pngs),
            "verified_seals":sum(len(m["outputs"]) for m in manifests)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ["source","measurement","output"]:
        parser.add_argument("--"+name,required=True)
    args=parser.parse_args()
    root=Path.cwd()
    out=new_run(root,"ismini","aoi-phase6-verification",args.output)
    try:
        result=run(root,root/args.source,root/args.measurement)
        write_json(out/"verification.json",result)
        finish_run(out,result)
    except Exception as error:
        finish_run(out,{"error":str(error)},"failed")
        raise
    print(result)


if __name__=="__main__":
    main()
