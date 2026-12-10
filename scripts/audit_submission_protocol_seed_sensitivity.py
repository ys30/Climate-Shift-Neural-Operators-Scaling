"""Paired seed-only sensitivity of protocol and architecture effects.
All comparisons use the SAME three summers and seed labels. No time resampling.
"""
import json,itertools
from pathlib import Path
import numpy as np
def load(n):return json.loads(Path("experiments",n+".json").read_text())
base=load("revision_five_seed_summary")["rows"]
t1=load("revision_t1_future_summary")["rows"]
t2=load("revision_t2_future_summary")["rows"]
t4=load("revision_t4_cnn_future_summary")["rows"]
lr=json.loads(Path("lr/lr_sensitivity_results.json").read_text())
assert lr["selected_lr_historical_only"]=={"S1":"0.0003","S2":"0.0003"}
draws=np.array(list(itertools.product(range(3),repeat=3)))
out=[]
def stats(d):
    d=np.asarray(d,float);assert d.shape==(3,) and np.isfinite(d).all()
    return {"seed_effects":d.tolist(),"mean":float(d.mean()),"seed_only_95_interval":np.quantile(d[draws].mean(axis=1),[.025,.975]).tolist(),"positive":int((d>0).sum()),"negative":int((d<0).sum()),"leave_one_out":[float(np.delete(d,i).mean()) for i in range(3)]}
def record(g,sc,protocol,metric,delta,orig):
    out.append({"gcm":g,"scenario":sc,"protocol":protocol,"metric":metric,"capacity":stats(delta),"change_in_capacity_contrast":stats(np.asarray(delta)-orig)})
for r in base:
    g,sc=r["gcm"],r["scenario"]
    for metric in ("rmse_K","event_day_recall"):
        orig=np.asarray(r["result"]["blocks"]["14"]["capacity_D2"][metric]["seed_effects"][:3])
        if g=="AWI":
            z=lr["scenarios"][sc]
            def val(cfg,s,rate):
                k=f"{cfg}-lr{rate}-seed{s}"
                return z["summer"][k]["weighted"]["rmse"] if metric=="rmse_K" else z["events"]["3"]["models"][k]["event_day_recall"]
            control=np.array([val("S2",s,"0.001")-val("S1",s,"0.001") for s in (11,22,33)])
            assert np.allclose(control,orig,atol=2e-5,rtol=0),(metric,control,orig)
            record(g,sc,"selected",metric,[val("S2",s,"0.0003")-val("S1",s,"0.0003") for s in (11,22,33)],orig)
            for p,rows in [("pseudo",t2),("long",t2),("cnn",t4)]:
                d=next(x["result"] for x in rows if x["scenario"]==sc)
                def v(cfg,s):
                    x=d[f"{p}-{cfg}-seed{s}"];return x["rmse_K"] if metric=="rmse_K" else x["event3"]["event_day_recall"]
                record(g,sc,p,metric,[v("S2",s)-v("S1",s) for s in (11,22,33)],orig)
        else:
            d=next(x["result"] for x in t1 if x["gcm"]==g and x["scenario"]==sc)
            def v(cfg,s):
                x=d[f"{cfg}-D2-seed{s}"];return x["rmse_K"] if metric=="rmse_K" else x["historical_p95"]["event_day_recall"]
            record(g,sc,"selected",metric,[v("S2",s)-v("S1",s) for s in (11,22,33)],orig)
assert len(out)==24
report={"seeds":[11,22,33],"years":[2030,2050,2080],"limitations":"Exact empirical paired seed-only sensitivity intervals from 27 ordered draws; no time or tuning-selection uncertainty. Architecture seed labels are paired by experimental design, not equivalent initial weights. Exploratory interactions, not causal effects.","rows":out}
Path("submission_protocol_seed_sensitivity.json").write_text(json.dumps(report,indent=2,allow_nan=False))
for x in out: print(json.dumps(x))
