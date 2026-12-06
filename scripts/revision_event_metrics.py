"""Major revision T6/T7: frozen D2 model event baselines and relative thresholds.
Future target thresholds are retrospective diagnostic definitions only, never fitted model inputs.
"""
import numpy as np
from event_duration_sensitivity import event_summary,target_distribution
from reference_shift_metrics import baseline_fit
def revision_events(a,b,t,yr,lat,p95,predictions,baseline):
    months=t.astype("datetime64[M]").astype(int)%12
    clim,am,beta=baseline
    preds={"persistence":a,"linear_anomaly_D2":clim[months]+beta[months]*(a-am[months])}
    preds.update({f"{c}-seed{s}":z for (c,s),z in predictions.items() if c.endswith("D2")})
    assert len(preds)==8
    def score(z,sel,threshold,k):
        r=event_summary(z[sel],b[sel],t[sel],yr[sel],lat,threshold,k)
        r["p99_bias_K"]=target_distribution(z[sel],t[sel],lat,threshold)["p99_K"]-target_distribution(b[sel],t[sel],lat,threshold)["p99_K"]
        return r
    out={}
    for label,sel in [("pooled",np.ones(len(t),dtype=bool))]+[(str(y),yr==y) for y in np.unique(yr)]:
        relative=p95.copy()
        for m in (5,6,7):
            q=sel&(months==m)
            assert q.sum()>=28
            relative[m]=np.quantile(b[q,0],.95,axis=0)
        # Annual-month P95 with ~30 days may yield very few 3-day events.
        # Preserve undefined denominators as null rather than treating them as zero.
        out[label]={}
        for name,threshold in [("historical_P95",p95),("evaluation_target_P95",relative)]:
            out[label][name]={"target_distribution":target_distribution(b[sel],t[sel],lat,threshold),
                "durations":{str(k):{n:score(z,sel,threshold,k) for n,z in preds.items()} for k in (3,5)}}
    return out
