"""Historical validation rank sensitivity, using checksum-audited archived summaries.
Intervals resample paired initialization indices only; validation dates fixed.
Selected-protocol comparisons are conditional on the historical selection.
"""
import json,itertools,hashlib
from pathlib import Path
import numpy as np
root=Path("archive")
for line in (root/"SHA256SUMS").read_text().splitlines():
    digest,name=line.split("  ",1)
    if name=="fit_inventory.json":
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest
        break
else: raise AssertionError("missing inventory checksum")
rows=json.loads((root/"fit_inventory.json").read_text())
assert len(rows)==165 and len({r["checkpoint_sha256"] for r in rows})==165
lookup={r["artifact"]:r for r in rows}
assert len(lookup)==165
def compare(gcm,protocol,seeds,names):
    a,b=[[lookup[names(cfg,s)] for s in seeds] for cfg in ("S1","S2")]
    assert all(x["training_npz_sha256"]==y["training_npz_sha256"] and x["seed"]==y["seed"] for x,y in zip(a,b))
    x=np.array([r["historical_rmse"] for r in a]);y=np.array([r["historical_rmse"] for r in b])
    d=y-x;n=len(d)
    assert np.isfinite(d).all()
    # Exact empirical paired bootstrap over all n^n seed draws.
    draws=np.array(list(itertools.product(range(n),repeat=n)))
    means=d[draws].mean(axis=1)
    return {"gcm":gcm,"protocol":protocol,"seeds":seeds,"S1_rmse":x.tolist(),"S2_rmse":y.tolist(),"paired_difference_K":d.tolist(),"mean_difference_K":float(d.mean()),"seed_only_percentile_interval_K":np.quantile(means,[.025,.975]).tolist(),"positive_seed_count":int((d>0).sum()),"leave_one_seed_out_K":[float(np.delete(d,i).mean()) for i in range(n)],"source_artifacts":[r["artifact"] for r in a+b]}
out=[]
for gcm in ("AWI","BCC-CSM2-MR","CAMS-CSM1-0"):
    def original(cfg,s):
        if gcm=="AWI":p="awi-density-fixed-full" if s<44 else "revision-awi-extra"
        else:p=("cross-gcm-full-" if s<44 else "revision-cross-extra-")+gcm
        return f"{p}-{cfg}-D2-seed{s}"
    out.append(compare(gcm,"original_five_seed",[11,22,33,44,55],original))
    out.append(compare(gcm,"original_three_seed",[11,22,33],original))
    def tuned(cfg,s):
        if gcm=="AWI":return f"awi-lr-0.0003-{cfg}-D2-seed{s}"
        p="cosine_wd" if gcm=="CAMS-CSM1-0" and cfg=="S1" else "low"
        return f"revision-tuning-{p}-{gcm}-{cfg}-D2-seed{s}"
    out.append(compare(gcm,"historically_selected",[11,22,33],tuned))
report={"source_archive_run":48196855397,"estimand":"equal seed mean S2 minus S1 validation RMSE","limitations":"Fixed historical validation dates; empirical seed-only intervals, not independent test or selection-adjusted inference. Three or five seeds cannot establish broad initialization population coverage.","rows":out}
Path("historical_rank_sensitivity.json").write_text(json.dumps(report,indent=2,allow_nan=False))
for r in out:print(json.dumps(r))
