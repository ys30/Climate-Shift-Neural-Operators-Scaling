import hashlib,json,statistics
from pathlib import Path
import numpy as np
import torch
from climate_shift.models import FNO2d
from fit_awi_scaling import verify_historical_only, REQUIRED_SHA

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
verify_historical_only("data/processed/e1_cmip6_v45_awi_historical.npz")
rows=[]
for config,shape in {"S0":(8,4,2),"S1":(32,8,4)}.items():
    for seed in (11,22,33):
        root=Path(f"inputs/awi-full-{config}-seed{seed}")
        r=json.loads((root/"historical_fit_summary.json").read_text())
        m=r["models"]["fno"]
        ckpt=root/m["checkpoint"]
        assert r["npz_sha256"]==REQUIRED_SHA and r["seed"]==seed and r["epochs"]==100
        assert r["ssp_data_read"] is False and r["tail_weight"]==0
        assert sha(ckpt)==m["checkpoint_sha256"] and len(m["history"])==100
        assert (m["width"],m["modes"],m["depth"])==shape
        w,k,d=shape
        model=FNO2d(width=w,modes_y=k,modes_x=k,depth=d)
        state=torch.load(ckpt,map_location="cpu",weights_only=True)
        assert state["training_npz_sha256"]==REQUIRED_SHA and state["seed"]==seed
        model.load_state_dict(state["state_dict"],strict=True)
        assert sum(p.numel()*(2 if p.is_complex() else 1) for p in model.parameters())==m["real_scalar_parameters"]
        rows.append(dict(config=config,seed=seed,sha256=sha(ckpt),params=m["real_scalar_parameters"],best_epoch=m["best_epoch"],elapsed_seconds=r["elapsed_seconds"],peak_rss_kib_linux=r["peak_rss_kib_linux"],rmse=m["validation_weighted"]["rmse"],mae=m["validation_weighted"]["mae"],bias=m["validation_weighted"]["bias"],recall=m["validation_local_p95"]["hot_recall"],precision=m["validation_local_p95"]["hot_precision"],history=m["history"]))
fields=("rmse","mae","bias","recall","precision","best_epoch","elapsed_seconds","peak_rss_kib_linux")
means={c:{f:statistics.mean(r[f] for r in rows if r["config"]==c) for f in fields} for c in ("S0","S1")}
out={"source_run":46513382306,"source_npz_sha256":REQUIRED_SHA,"rows":rows,"means":means,"ssp_data_read":False}
Path("audit").mkdir(exist_ok=True)
Path("audit/summary.json").write_text(json.dumps(out,indent=2,allow_nan=False))
print(json.dumps(means,indent=2))
