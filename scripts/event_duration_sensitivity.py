"""Frozen summer event-duration sensitivity; no refitting."""
import numpy as np
def event_summary(pred, truth, times, years, lat, p95, minimum_days):
    threshold=p95[times.astype("datetime64[M]").astype(int)%12]
    hot_y=truth[:,0]>threshold; hot_p=pred[:,0]>threshold
    wt=np.broadcast_to(np.cos(np.deg2rad(lat))[:,None],hot_y.shape[1:])
    # Mark days belonging to a run of >=3 days; never join separate summers.
    def events(mask,values):
        event_days=np.zeros_like(mask); counts=0.;dur=0.;intensity=0.;censored=0.
        for year in np.unique(years):
            ids=np.flatnonzero(years==year); z=mask[ids]; n=len(ids)
            for i in range(z.shape[1]):
                for j in range(z.shape[2]):
                    a=np.flatnonzero(np.diff(np.r_[False,z[:,i,j],False].astype(np.int8))==1)
                    b=np.flatnonzero(np.diff(np.r_[False,z[:,i,j],False].astype(np.int8))==-1)
                    for start,end in zip(a,b):
                        if end-start<minimum_days: continue
                        # Boundary-touching events are right/left censored for duration.
                        event_days[ids[start:end],i,j]=True
                        weight=wt[i,j]
                        if start==0 or end==n:
                            censored+=weight; continue
                        counts+=weight;dur+=weight*(end-start)
                        intensity+=weight*float(np.sum(values[ids[start:end],0,i,j]-threshold[ids[start:end],i,j]))
        return event_days,{"weighted_uncensored_event_count":counts,"weighted_censored_event_count":censored,
          "mean_uncensored_duration_days":dur/counts if counts else None,
          "mean_uncensored_event_day_excess_K":intensity/dur if dur else None}
    ey,sy=events(hot_y,truth); ep,sp=events(hot_p,pred)
    w=np.broadcast_to(wt,ey.shape)
    tp=float(w[ey&ep].sum()); ny=float(w[ey].sum()); npred=float(w[ep].sum())
    return {"target":sy,"prediction":sp,"event_day_recall":tp/ny if ny else None,
      "event_day_precision":tp/npred if npred else None,"event_day_fraction_target":ny/w.sum(),"event_day_fraction_prediction":npred/w.sum()}


def compare_events(a,b,t,yr,lat,p95,predictions):
    result={}
    for k in (3,5):
        result[str(k)]={"persistence":event_summary(a,b,t,yr,lat,p95,k),"models":{f"{cfg}-seed{s}":event_summary(z,b,t,yr,lat,p95,k) for (cfg,s),z in predictions.items()}}
    return result

def target_distribution(z,t,lat,p95):
    z=z[:,0].astype(float);w=np.broadcast_to(np.cos(np.deg2rad(lat))[None,:,None],z.shape)
    mean=float(np.average(z,weights=w));sd=float(np.sqrt(np.average((z-mean)**2,weights=w)))
    v=z.ravel();wt=w.ravel();o=np.argsort(v)
    q=np.interp([.5,.95,.99],(np.cumsum(wt[o])-.5*wt[o])/wt.sum(),v[o])
    hot=z>p95[t.astype("datetime64[M]").astype(int)%12]
    return {"mean_K":mean,"pooled_sd_K":sd,"p50_K":float(q[0]),"p95_K":float(q[1]),"p99_K":float(q[2]),"hot_fraction":float(np.average(hot,weights=w))}
