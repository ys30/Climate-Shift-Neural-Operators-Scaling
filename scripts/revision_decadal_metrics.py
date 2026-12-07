"""Revision T9: nine decadal summers; no future training or model selection."""
import numpy as np
from event_duration_sensitivity import target_distribution
SEEDS=(11,22,33,44,55)
YEARS=tuple(range(2020,2101,10))
def mask(z,th,yr,k):
    hot=z[:,0]>th; out=np.zeros_like(hot)
    for year in np.unique(yr):
        ids=np.flatnonzero(yr==year)
        assert len(ids)==92
        h=hot[ids]
        for i in range(len(ids)-k+1):
            out[ids[i:i+k]] |= np.all(h[i:i+k],axis=0)
    return out
def decadal_metrics(a,b,t,yr,lat,p95,predictions,baseline,allow_partial=False):
    years=tuple(int(y) for y in np.unique(yr))
    assert set(years)<=set(YEARS) and len(t)==92*len(years)
    assert allow_partial or years==YEARS
    assert all(np.sum(yr==y)==92 for y in years)
    assert set(predictions)=={(c,s) for c in ("S1-D2","S2-D2") for s in SEEDS}
    months=t.astype("datetime64[M]").astype(int)%12
    clim,am,beta=baseline
    preds={"persistence":a,"linear_anomaly_D2":clim[months]+beta[months]*(a-am[months])}
    preds.update({f"{c}-seed{s}":z for (c,s),z in predictions.items()})
    w=np.broadcast_to(np.cos(np.deg2rad(lat))[:,None],b.shape[-2:])
    daily={n:np.average((z[:,0].astype(float)-b[:,0])**2,axis=(1,2),weights=w) for n,z in preds.items()}
    relative=p95.copy()
    for m in (5,6,7):
        relative[m]=np.quantile(b[months==m,0],.95,axis=0)
    out={"years":list(years),"relative_threshold":"pooled available summers, retrospective target-only P95","scopes":{}}
    for label,sel in [("pooled",np.ones(len(t),bool))]+[(str(y),yr==y) for y in years]:
        out["scopes"][label]={"target_distribution":target_distribution(b[sel],t[sel],lat,p95),"models":{}}
        for n,z in preds.items():
            out["scopes"][label]["models"][n]={"rmse_K":float(np.sqrt(daily[n][sel].mean())),"p99_bias_K":target_distribution(z[sel],t[sel],lat,p95)["p99_K"]-target_distribution(b[sel],t[sel],lat,p95)["p99_K"]}
    for name,thr in [("historical_P95",p95),("relative_P95",relative)]:
        for k in (3,5):
            target=mask(b,thr[months],yr,k)
            den=np.sum(target*w,axis=(1,2))
            for n,z in preds.items():
                pred=mask(z,thr[months],yr,k)
                tp=np.sum((pred&target)*w,axis=(1,2)); pn=np.sum(pred*w,axis=(1,2))
                for label,sel in [("pooled",np.ones(len(t),bool))]+[(str(y),yr==y) for y in years]:
                    out["scopes"][label]["models"][n][f"{name}_{k}"]={"recall":float(tp[sel].sum()/den[sel].sum()) if den[sel].sum()>0 else None,"precision":float(tp[sel].sum()/pn[sel].sum()) if pn[sel].sum()>0 else None,"target_event_fraction":float(den[sel].sum()/(sel.sum()*w.sum()))}
    return out
