"""T2 exposure controls: historical provenance and original three-summer replay."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from evaluate_awi_common_summers import manifest_entry
import evaluate_awi_common_summers as source
from fit_awi_scaling import verify_historical_only
from fit_awi_density_fixed_steps import verify_density
from climate_shift.models import FNO2d
from climate_shift.metrics import latitude_weighted_metrics
from event_duration_sensitivity import event_summary,target_distribution
def main():
    torch.set_num_threads(1)
    source.YEARS=(2030,2050,2080)
    d0="data/processed/e1_cmip6_v45_awi_historical.npz"
    datasets={"pseudo":verify_historical_only(d0),"long":verify_density("data/dense/awi_d2.npz",d0,"D2")}
    models={};historical={}
    for arm,ds in datasets.items():
        x,y,years,lat,t,tr,va,p95,ref,digest=ds
        mu=float(y[tr].mean());sd=float(y[tr].std())
        steps=11300 if arm=="pseudo" else 45000
        for cfg,w in (("S1",32),("S2",64)):
            for seed in (11,22,33):
                name=f"{arm}-{cfg}-seed{seed}"
                root=Path(f"inputs/revision-exposure-{arm}-{cfg}-D2-seed{seed}")
                r=json.loads((root/"historical_fit_summary.json").read_text())
                m=r["models"]["fno"];path=root/m["checkpoint"]
                sha=hashlib.sha256(path.read_bytes()).hexdigest()
                assert sha==m["checkpoint_sha256"] and r["npz_sha256"]==digest
                assert r["arm"]==arm and r["seed"]==seed and r["ssp_data_read"] is False
                assert r["optimizer_steps_total"]==steps and r["unique_training_pairs"]==int(tr.sum()) and r["nominal_training_entries"]==3600
                ck=torch.load(path,map_location="cpu",weights_only=True)
                assert ck["arm"]==arm and ck["seed"]==seed and ck["training_npz_sha256"]==digest
                assert ck["optimizer_steps_total"]==steps and ck["best_epoch"]==m["best_epoch"]
                assert (ck["model_width"],ck["fno_modes"],ck["fno_depth"])==(w,8,4)
                assert abs(ck["normalization_mean_K"]-mu)<1e-5 and abs(ck["normalization_sd_K"]-sd)<1e-5
                assert np.allclose(ck["training_only_monthly_p95_K"].numpy(),p95,atol=5e-5,rtol=0)
                model=FNO2d(width=w,modes_y=8,modes_x=8,depth=4);model.load_state_dict(ck["state_dict"],strict=True);model.eval()
                with torch.no_grad(): pred=np.concatenate([model(torch.from_numpy(z)).numpy()*sd+mu for z in np.array_split((x[va]-mu)/sd,30)])
                assert np.isclose(latitude_weighted_metrics(pred,y[va],lat)["rmse"],m["validation_weighted"]["rmse"],rtol=1e-5)
                models[name]=(model,mu,sd)
                historical[name]={"sha256":sha,"rmse_K":m["validation_weighted"]["rmse"],"best_epoch":m["best_epoch"],"updates":steps}
    assert len(models)==12
    row=manifest_entry(json.loads(Path("experiments/cmip6_v40_first_two_catalog_triples.json").read_text()))
    report={"historical":historical,"scenarios":{},"source_run":47857348254}
    for scenario in ("ssp245","ssp585"):
        a,b,yr,t=source.read_contiguous_summer(row[scenario]["store"],scenario,lat)
        assert len(t)==276 and tuple(np.unique(yr))==source.YEARS
        result={}
        for name,(model,mu,sd) in models.items():
            with torch.no_grad(): z=np.concatenate([model(torch.from_numpy(v)).numpy()*sd+mu for v in np.array_split((a-mu)/sd,35)])
            result[name]={"rmse_K":latitude_weighted_metrics(z,b,lat)["rmse"],"event3":event_summary(z,b,t,yr,lat,p95,3),"event5":event_summary(z,b,t,yr,lat,p95,5),"p99_bias_K":target_distribution(z,t,lat,p95)["p99_K"]-target_distribution(b,t,lat,p95)["p99_K"]}
        report["scenarios"][scenario]=result
        print(json.dumps({"scenario":scenario,"result":result}),flush=True)
    Path("exposure_results.json").write_text(json.dumps(report,indent=2,allow_nan=False))
if __name__=="__main__":main()
