"""Cross-check historical RMSE in independent checkpoint replay and T12 inventory.
No model fitting; compare the same original and selected AWI seeds.
"""
import json
from pathlib import Path
import numpy as np
lr=json.loads(Path("lr/lr_sensitivity_results.json").read_text())
t12=json.loads(Path("experiments/revision_t12_historical_rank_summary.json").read_text())
assert lr["selected_lr_historical_only"]=={"S1":"0.0003","S2":"0.0003"}
out=[]
for protocol,rate in [("original_three_seed","0.001"),("historically_selected","0.0003")]:
    r=next(x for x in t12["rows"] if x["gcm"]=="AWI" and x["protocol"]==protocol)
    assert r["seeds"]==[11,22,33]
    for cfg in ("S1","S2"):
        for i,seed in enumerate(r["seeds"]):
            key=f"{cfg}-lr{rate}-{seed}"
            replay=lr["historical"][key]["rmse"]
            archive=r[f"{cfg}_rmse"][i]
            ok=bool(np.isclose(replay,archive,rtol=1e-5,atol=1e-8))
            out.append({"protocol":protocol,"config":cfg,"seed":seed,"replay_rmse_K":replay,"archive_rmse_K":archive,"difference_K":replay-archive,"match":ok,"replay_checkpoint_sha256":lr["checkpoint_sha256"][key],"archive_artifact":r["source_artifacts"][i+(3 if cfg=="S2" else 0)]})
report={"source_runs":[47587663963,48353474985],"rows":out,"all_match":all(x["match"] for x in out),"tolerance":{"rtol":1e-5,"atol":1e-8},"scope":"numeric cross-check, not a new checkpoint replay"}
Path("historical_rmse_crosscheck.json").write_text(json.dumps(report,indent=2,allow_nan=False))
for x in out:print(json.dumps(x))
print(json.dumps({"all_match":report["all_match"]}))
assert len(out)==12 and report["all_match"],"Historical replay/inventory discrepancy requires investigation"
