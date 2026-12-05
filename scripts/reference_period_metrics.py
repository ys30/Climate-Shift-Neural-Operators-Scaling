"""Evaluation-only near-present SSP reference and matched future cohorts.
No tuning on reference or future data. Baselines fitted only on historical D0.
"""
import numpy as np
from evaluate_awi_bootstrap import score
REFERENCE_YEARS=tuple(range(2015,2025))
FUTURE_YEARS=(2030,2050,2080)
def baseline_fit(x,y,times,train):
    months=times.astype("datetime64[M]").astype(int)%12
    climatology=[];source_mean=[];slope=[]
    for m in range(12):
        sel=train&(months==m);assert sel.sum()==75
        a=x[sel].astype(float);b=y[sel].astype(float)
        am=a.mean(axis=0);bm=b.mean(axis=0)
        v=np.sum((a-am)**2,axis=0)
        beta=np.divide(np.sum((a-am)*(b-bm),axis=0),v,out=np.zeros_like(v),where=v>1e-8)
        climatology.append(bm);source_mean.append(am);slope.append(beta)
    return tuple(np.stack(z) for z in (climatology,source_mean,slope))
def evaluate_cohorts(a,b,yr,t,lat,p95,predictions,baseline):
    months=t.astype("datetime64[M]").astype(int)%12
    clim,am,beta=baseline
    preds={"persistence":a,"climatology":clim[months],"linear_anomaly":clim[months]+beta[months]*(a-am[months])}
    preds.update({f"{c}-seed{s}":z for (c,s),z in predictions.items()})
    result={}
    for scope,sel in [("reference",yr<=2024),("future",yr>=2030)]+[(str(v),yr==v) for v in REFERENCE_YEARS+FUTURE_YEARS]:
        n=int(sel.sum());assert n==(240 if scope=="reference" else 72 if scope=="future" else 24)
        p=score(a[sel],b[sel],t[sel],lat,p95)["weighted"]["rmse"]
        rows={}
        for name,z in preds.items():
            r=score(z[sel],b[sel],t[sel],lat,p95)
            r["rmse_skill_vs_persistence"]=1-r["weighted"]["rmse"]/p
            r["mse_skill_vs_persistence"]=1-(r["weighted"]["rmse"]/p)**2
            rows[name]=r
        result[scope]={"n_pairs":n,"models":rows}
    result["future_minus_reference"]={}
    for name in preds:
        r=result["reference"]["models"][name];f=result["future"]["models"][name]
        result["future_minus_reference"][name]={"rmse_K":f["weighted"]["rmse"]-r["weighted"]["rmse"],"rmse_skill":f["rmse_skill_vs_persistence"]-r["rmse_skill_vs_persistence"]}
    return result
