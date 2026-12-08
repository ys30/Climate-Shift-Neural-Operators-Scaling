"""Land-only and fractional-land-weight sensitivity on frozen common summers."""
import json
from pathlib import Path
import numpy as np
from revision_decadal_metrics import mask
def evaluate_land(a,b,t,yr,lat,p95,predictions,baseline,gcm):
    audit=json.loads(Path("land/land_mask_audit.json").read_text())
    candidates=audit["models"][gcm]["candidates"]
    candidates=[r for r in candidates if r["status"]=="verified_native_grid" and r["same_member"]]
    assert candidates,"No verified matching native mask"
    candidates.sort(key=lambda r:(r["experiment_id"]!="historical",r["experiment_id"],r["zstore"]))
    selected=candidates[0]
    land=np.asarray(selected["land_fraction_percent"],dtype=float)/100
    assert land.shape==b.shape[-2:] and np.isfinite(land).all() and land.min()>=0 and land.max()<=1
    assert tuple(np.unique(yr))==tuple(range(2020,2091,10)) and len(t)==736
    assert len(predictions)==10
    months=t.astype("datetime64[M]").astype(int)%12
    clim,am,beta=baseline
    preds={"persistence":a,"linear_anomaly_D2":clim[months]+beta[months]*(a-am[months])}
    preds.update({f"{c}-seed{s}":z for (c,s),z in predictions.items()})
    relative=p95.copy()
    for m in (5,6,7): relative[m]=np.quantile(b[months==m,0],.95,axis=0)
    area=np.broadcast_to(np.cos(np.deg2rad(lat))[:,None],land.shape)
    weights={"all":area,"land_ge50":area*(land>=.5),"land_fraction":area*land}
    def q99(z,w):
        v=z[:,0].ravel(); ww=np.broadcast_to(w,z[:,0].shape).ravel()
        keep=ww>0; v=v[keep]; ww=ww[keep]
        order=np.argsort(v); v=v[order]; ww=ww[order]
        return float(v[np.searchsorted(np.cumsum(ww),.99*ww.sum())])
    out={"years":list(map(int,np.unique(yr))),"mask_source":{k:v for k,v in selected.items() if k!="land_fraction_percent"},"mask_agreement":all(np.array_equal(land,np.asarray(r["land_fraction_percent"])/100) for r in candidates),"spatial_scopes":{}}
    for scope,w in weights.items():
        assert w.sum()>0
        target_p99=q99(b,w)
        out["spatial_scopes"][scope]={"weight_sum":float(w.sum()),"models":{}}
        for n,z in preds.items():
            d={"rmse_K":float(np.sqrt(np.sum((z[:,0].astype(float)-b[:,0])**2*w)/(len(t)*w.sum()))),"p99_bias_K":q99(z,w)-target_p99}
            for label,thr in (("historical_P95",p95),("relative_P95",relative)):
                for k in (3,5):
                    y=mask(b,thr[months],yr,k); p=mask(z,thr[months],yr,k)
                    tp=float(np.sum((y&p)*w));ny=float(np.sum(y*w));npred=float(np.sum(p*w))
                    d[f"{label}_{k}"]={"recall":tp/ny if ny else None,"precision":tp/npred if npred else None,"target_event_fraction":ny/(len(t)*w.sum())}
            out["spatial_scopes"][scope]["models"][n]=d
    return out
