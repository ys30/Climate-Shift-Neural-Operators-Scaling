"""Evaluation-only near-present SSP reference and matched future cohorts.
No tuning on reference or future data. Baselines fitted on matched historical densities.
"""
import numpy as np
from evaluate_awi_bootstrap import score
REFERENCE_YEARS=tuple(range(2015,2025))
FUTURE_YEARS=(2030,2050,2080)
def baseline_fit(x,y,times,train):
    months=times.astype("datetime64[M]").astype(int)%12
    climatology=[];source_mean=[];slope=[]
    for m in range(12):
        sel=train&(months==m);assert sel.sum() in (75,150,300)
        a=x[sel].astype(float);b=y[sel].astype(float)
        am=a.mean(axis=0);bm=b.mean(axis=0)
        v=np.sum((a-am)**2,axis=0)
        beta=np.divide(np.sum((a-am)*(b-bm),axis=0),v,out=np.zeros_like(v),where=v>1e-8)
        climatology.append(bm);source_mean.append(am);slope.append(beta)
    return tuple(np.stack(z) for z in (climatology,source_mean,slope))
def evaluate_cohorts(a,b,yr,t,lat,p95,predictions,baseline):
    months=t.astype("datetime64[M]").astype(int)%12
    preds={"persistence":a}
    for density,(clim,am,beta) in baseline.items():
        preds[f"climatology_{density}"]=clim[months]
        preds[f"linear_anomaly_{density}"]=clim[months]+beta[months]*(a-am[months])
    preds["climatology"]=preds["climatology_D0"]
    preds["linear_anomaly"]=preds["linear_anomaly_D0"]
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
    result["shift_bootstrap"]=shift_bootstrap(a,b,yr,t,lat,predictions)
    return result

def shift_bootstrap(a,b,yr,t,lat,predictions,n=4000):
    """Paired month resampling within each year, independent between periods.
    Year-resampling sensitivity retains complete years; only 3 future years.
    Seed resampling is paired across arms and periods. No causal interpretation.
    """
    seeds=(11,22,33)
    wt=np.broadcast_to(np.cos(np.deg2rad(lat))[:,None],b.shape[-2:])
    def daily(z):return np.average((z[:,0].astype(float)-b[:,0])**2,axis=(1,2),weights=wt)
    p=daily(a);m={k:daily(z) for k,z in predictions.items()}
    rng=np.random.default_rng(20261205)
    months=t.astype("datetime64[M]").astype(int)%12
    def indices(years,mode):
        groups=np.array([[np.flatnonzero((yr==y)&(months==mon)) for mon in range(12)] for y in years])
        assert groups.shape==(len(years),12,2)
        if mode=="month":
            sampled=rng.integers(0,12,size=(n,len(years),12))
            return groups[np.arange(len(years))[None,:,None],sampled].reshape(n,-1)
        sampled=rng.integers(0,len(years),size=(n,len(years)))
        return groups[sampled].reshape(n,-1)
    def contrast(idx,density,metric):
        r=np.stack([np.sqrt(m[f"S2-{density}",s][idx].mean(axis=-1))-np.sqrt(m[f"S1-{density}",s][idx].mean(axis=-1)) for s in seeds])
        if metric=="skill_loss":r=r/np.sqrt(p[idx].mean(axis=-1))
        return r
    out={"replicates":n,"estimand":"future minus reference S2-S1 RMSE or persistence-normalized RMSE loss","modes":{}}
    for mode in ("month","year"):
        ref=indices(REFERENCE_YEARS,mode);fut=indices(FUTURE_YEARS,mode)
        si=rng.integers(0,3,size=(3,n));ri=np.arange(n)[None,:]
        rows={}
        for density in ("D0","D1","D2"):
            rows[density]={}
            for metric in ("rmse_K","skill_loss"):
                point=(contrast(np.flatnonzero(yr>=2030)[None,:],density,metric)-contrast(np.flatnonzero(yr<=2024)[None,:],density,metric))[:,0]
                draws=contrast(fut,density,metric)-contrast(ref,density,metric)
                rows[density][metric]={"mean":float(point.mean()),"seed_effects":point.tolist(),"conditional_95_interval":np.quantile(draws.mean(axis=0),[.025,.975]).tolist(),"joint_seed_95_sensitivity":np.quantile(draws[si,ri].mean(axis=0),[.025,.975]).tolist()}
        out["modes"][mode]=rows
    return out
