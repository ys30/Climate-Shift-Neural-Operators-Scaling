"""T1 historical-only protocol selection, frozen before SSP evaluation."""
import hashlib,json
from pathlib import Path
from fit_cross_gcm_density import PINNED
from statistics import mean
protocols=("original","low","high","cosine_wd")
seeds=(11,22,33)
rows=[]; choices={}
for gcm in PINNED:
    for cfg,width in (("S1",32),("S2",64)):
        scores={}
        for protocol in protocols:
            metrics=[]
            for seed in seeds:
                prefix="cross-gcm-full" if protocol=="original" else f"revision-tuning-{protocol}"
                root=Path("inputs")/f"{prefix}-{gcm}-{cfg}-D2-seed{seed}"
                r=json.loads((root/"historical_fit_summary.json").read_text())
                m=r["models"]["fno"]
                assert r["gcm"]==gcm and r["density"]=="D2" and r["seed"]==seed
                assert r["npz_sha256"]==PINNED[gcm]["D2"] and r["ssp_data_read"] is False
                assert r["optimizer_steps_total"]==11300 and r["validation_count"]==240
                assert r["epochs"]==100 and r["tail_weight"]==0
                assert (m["width"],m["modes"],m["depth"])==(width,8,4)
                if protocol!="original": assert r["protocol"]==protocol
                sha=hashlib.sha256((root/m["checkpoint"]).read_bytes()).hexdigest()
                assert sha==m["checkpoint_sha256"]
                loss=m["best_validation_mse_standardized"]
                assert loss==min(h["validation_mse_standardized"] for h in m["history"])
                metrics.append(loss)
                rows.append(dict(gcm=gcm,config=cfg,protocol=protocol,seed=seed,sha256=sha,validation_mse_standardized=loss,validation_rmse_K=m["validation_weighted"]["rmse"],best_epoch=m["best_epoch"]))
            scores[protocol]=mean(metrics)
        selected=min(protocols,key=lambda p:scores[p])
        choices[f"{gcm}/{cfg}"]={"selected":selected,"mean_validation_mse":scores}
        print(json.dumps({"gcm":gcm,"config":cfg,**choices[f"{gcm}/{cfg}"]}),flush=True)
assert len(rows)==48 and len(choices)==4
Path("t1_selection.json").write_text(json.dumps({"source_runs":[47222473364,47741880014],"selection_metric":"mean historical standardized unweighted validation MSE","ssp_data_read":False,"choices":choices,"rows":rows},indent=2,allow_nan=False))
