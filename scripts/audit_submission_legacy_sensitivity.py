"""Export frozen exploratory Holm and AWI tail-loss results for supplementary tables."""
import json
from pathlib import Path
import numpy as np
a=list(Path("holm").rglob("core_effects.json"))
assert len(a)==1
rows=json.loads(a[0].read_text())
assert len(rows)==18
for n in (7,14):
    p=np.array([r[f"p{n}_approx"] for r in rows])
    i=np.argsort(p); adjusted=np.empty(18)
    adjusted[i]=np.minimum(1,np.maximum.accumulate(p[i]*(18-np.arange(18))))
    assert np.allclose(adjusted,[r[f"holm{n}_approx"] for r in rows],rtol=0,atol=1e-12)
assert len({(r["gcm"],r["scenario"],r["contrast"],r["metric"]) for r in rows})==18
b=json.loads(Path("base/ssp_results.json").read_text())
t=json.loads(Path("tail/ssp_results.json").read_text())
assert t["tail_weight"]==3 and t["ssp_used_for_fitting_or_selection"] is False
assert b["historical_sha256"]==t["historical_sha256"]
out=[]
for sc in ("ssp245","ssp585"):
    for cfg in ("S0","S1"):
        u=b["scenarios"][sc]["all"];v=t["scenarios"][sc]["all"]
        assert u["n_pairs"]==v["n_pairs"]==72
        for metric in ("weighted_rmse_K","local_p95_recall","local_p95_precision","weighted_bias_K"):
            x=u["models"][cfg][metric];y=v["models"][cfg][metric]
            assert len(x["individual"])==len(y["individual"])==3
            d=np.array(y["individual"])-np.array(x["individual"])
            assert np.isclose(d.mean(),y["mean"]-x["mean"])
            out.append({"scenario":sc,"config":cfg,"metric":metric,"unweighted":x,"weighted":y,"paired_difference":d.tolist(),"mean_difference":float(d.mean())})
report={"holm_source_run":47494015215,"tail_source_run":46566879127,"baseline_source_run":46557641794,"holm":rows,"tail":out,"limitations":"Holm family defined post hoc, conditional on original three seeds; sparse hot-cell recall is not contiguous event-day recall. Tail comparisons descriptive only."}
Path("submission_legacy_sensitivity.json").write_text(json.dumps(report,indent=2,allow_nan=False))
for r in rows: print(json.dumps({"kind":"holm",**r}))
for r in out: print(json.dumps({"kind":"tail",**r}))
