"""Paired within-summer moving-block bootstrap, conditional on five fitted seeds and eight sampled summers.
Resample full daily spatial fields jointly for all arms. Event-day labels are
computed on original uninterrupted sequences, never on artificial block joins.
"""
import numpy as np
SEEDS=(11,22,33,44,55)
YEARS=(2030,2050,2080)
def event_mask(z,threshold,years):
    hot=z[:,0]>threshold
    out=np.zeros_like(hot)
    for year in np.unique(years):
        ids=np.flatnonzero(years==year)
        h=hot[ids]
        for i in range(len(ids)-2):
            triple=h[i]&h[i+1]&h[i+2]
            out[ids[i:i+3]] |= triple
    return out

def paired_bootstrap(predictions,truth,times,years,lat,p95,n=4000):
    assert n>=1000 and tuple(np.unique(years))==tuple(range(2020,2091,10)) and len(years)==736
    wt=np.broadcast_to(np.cos(np.deg2rad(lat))[:,None],truth.shape[-2:])
    threshold=p95[times.astype("datetime64[M]").astype(int)%12]
    target=event_mask(truth,threshold,years)
    denominator=np.sum(target*wt,axis=(1,2))
    stats={}
    for (cfg,seed),z in predictions.items():
        mse=np.average((z[:,0].astype(float)-truth[:,0])**2,axis=(1,2),weights=wt)
        tp=np.sum((event_mask(z,threshold,years)&target)*wt,axis=(1,2))
        stats[cfg,seed]=(mse,tp)
    configs=sorted({k[0] for k in stats})
    assert all((c,s) in stats for c in configs for s in SEEDS)
    contrasts=[]
    for d in ("D0","D1","D2"):
        if all(f"{c}-{d}" in configs for c in ("S1","S2")):
            contrasts.append((f"capacity_{d}",{f"S2-{d}":1,f"S1-{d}":-1}))
    for c in ("S1","S2"):
        if all(f"{c}-{d}" in configs for d in ("D0","D2")):
            contrasts.append((f"density_{c}",{f"{c}-D2":1,f"{c}-D0":-1}))
        if all(f"{c}-{d}" in configs for d in ("D1","D2")):
            contrasts.append((f"density_D2_D1_{c}",{f"{c}-D2":1,f"{c}-D1":-1}))
    if all(f"{c}-{d}" in configs for c in ("S1","S2") for d in ("D1","D2")):
        contrasts.append(("interaction_D2_D1",{"S2-D2":1,"S2-D1":-1,"S1-D2":-1,"S1-D1":1}))
    if all(f"{c}-{d}" in configs for c in ("S1","S2") for d in ("D0","D2")):
        contrasts.append(("interaction_D2_D0",{"S2-D2":1,"S2-D0":-1,"S1-D2":-1,"S1-D0":1}))
    def evaluate(idx):
        den=denominator[idx].sum(axis=-1)
        assert np.all(den>0)
        result={}
        for c in configs:
            result[c]={"rmse_K":np.stack([np.sqrt(stats[c,s][0][idx].mean(axis=-1)) for s in SEEDS]),
                "event_day_recall":np.stack([stats[c,s][1][idx].sum(axis=-1)/den for s in SEEDS])}
        return result
    obs=evaluate(np.arange(len(years))[None,:])
    out={"estimand":"equal seed mean of metric differences, conditional on sampled summers and fitted seeds",
         "replicates":n,"blocks":{}}
    out["leave_one_out"]={}
    for name,weights in contrasts:
        out["leave_one_out"][name]={}
        for metric in ("rmse_K","event_day_recall"):
            point=sum(v*obs[c][metric][:,0] for c,v in weights.items())
            summer={}
            for year in np.unique(years):
                subset=evaluate(np.flatnonzero(years!=year)[None,:])
                summer[str(year)]=float(sum(v*subset[c][metric][:,0] for c,v in weights.items()).mean())
            out["leave_one_out"][name][metric]={"omit_seed":{str(s):float(np.delete(point,i).mean()) for i,s in enumerate(SEEDS)},"omit_summer":summer}
    for length in (7,14):
        rng=np.random.default_rng(20261204+length)
        chunks=[]
        for year in np.unique(years):
            ids=np.flatnonzero(years==year);assert len(ids)==92
            starts=rng.integers(0,len(ids)-length+1,size=(n,int(np.ceil(len(ids)/length))))
            chunks.append(ids[(starts[:,:,None]+np.arange(length)).reshape(n,-1)[:,:len(ids)]])
        idx=np.concatenate(chunks,axis=1)
        boot=evaluate(idx)
        seed_idx=rng.integers(0,len(SEEDS),size=(len(SEEDS),n))
        replicate_idx=np.arange(n)[None,:]
        result={}
        for name,weights in contrasts:
            result[name]={}
            for metric in ("rmse_K","event_day_recall"):
                point=sum(v*obs[c][metric][:,0] for c,v in weights.items())
                seed_draws=sum(v*boot[c][metric] for c,v in weights.items())
                draws=seed_draws.mean(axis=0)
                joint=seed_draws[seed_idx,replicate_idx].mean(axis=0)
                result[name][metric]={"mean":float(point.mean()),"seed_effects":point.tolist(),
                  "percentile_95_CI":np.quantile(draws,[.025,.975]).tolist(),
                  "seed_and_block_sensitivity_95_interval":np.quantile(joint,[.025,.975]).tolist(),
                  "seed_sd":float(np.std(point,ddof=1))}
        out["blocks"][str(length)]=result
    return out
