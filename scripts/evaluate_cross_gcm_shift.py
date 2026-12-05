"""Independent native-grid SSP replay, historical-only checkpoint provenance."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from fit_cross_gcm_density import verify_density,PINNED
from evaluate_awi_density_fixed_ssp import score,summarize_seed_scores,YEARS,SCENARIOS,plan
from audit_cmip6_awi_daily_pairs import contiguous_span,exact_daily_pair_indices
from climate_shift.models import FNO2d
from reference_shift_metrics import REFERENCE_YEARS,FUTURE_YEARS,baseline_fit,evaluate_cohorts

def read_future(row,scenario,lat,lon,cal):
    import fsspec,xarray as xr
    store=row[scenario]["store"]
    assert store.startswith("gs://cmip6/") and f"/{scenario}/" in store and "/day/tas/" in store and f"/{row['source_id']}/" in store
    ds=xr.open_zarr(fsspec.get_mapper(store,anon=True,token="anon"),consolidated=True,decode_times=False,chunks=None,mask_and_scale=True)
    try:
        v=ds.tas;assert v.attrs.get("units")=="K" and set(v.dims)=={"time","lat","lon"}
        la=np.asarray(ds.lat.values,dtype=float);lo=np.asarray(ds.lon.values,dtype=float)%360
        ilat=contiguous_span(la,25,50);ilon=contiguous_span(lo,235,260)
        assert np.array_equal(la[ilat],lat) and np.array_equal(lo[ilon],lon)
        t=ds.time; assert str(t.attrs.get("calendar",t.encoding.get("calendar","standard")))==cal
        units=str(t.attrs["units"]);num=np.asarray(t.values,dtype=float)
        x=[];y=[];yr=[];times=[]
        for year,month,day in ((yr,m,d) for yr in REFERENCE_YEARS+FUTURE_YEARS for m in range(1,13) for d in (8,20)):
            i,j,a,b=exact_daily_pair_indices(num,(year,month,day),units,cal)
            assert a[:10]==f"{year:04d}-{month:02d}-{day:02d}" and b[:7]==a[:7]
            xx=np.asarray(v.isel(time=i,lat=ilat,lon=ilon).transpose("lat","lon").values,dtype=np.float32)
            yy=np.asarray(v.isel(time=j,lat=ilat,lon=ilon).transpose("lat","lon").values,dtype=np.float32)
            assert xx.shape==yy.shape==(23,23) and np.isfinite(xx).all() and np.isfinite(yy).all()
            assert min(xx.min(),yy.min())>150 and max(xx.max(),yy.max())<350
            x.append(xx[None]);y.append(yy[None]);yr.append(year);times.append(np.datetime64(f"{year:04d}-{month:02d}-15"))
        assert len(x)==312
        return np.stack(x),np.stack(y),np.array(yr),np.array(times)
    finally: ds.close()

def main():
    p=argparse.ArgumentParser();p.add_argument("--gcm",choices=list(PINNED),required=True);args=p.parse_args();gcm=args.gcm
    torch.set_num_threads(1)
    root=Path("data/native");manifest=json.loads((root/"manifest.json").read_text())
    models={};norms={};hashes={};historical={};baseline={}
    for density in ("D0","D1","D2"):
        x,y,years,lat,times,tr,va,p95,ref,digest=verify_density(root,gcm,density)
        baseline[density]=baseline_fit(x,y,times,tr)
        mu=float(y[tr].mean());sd=float(y[tr].std())
        for config,(w,k,d) in {"S1":(32,8,4),"S2":(64,8,4)}.items():
            for seed in (11,22,33):
                cfg=f"{config}-{density}";path=Path(f"inputs/cross-gcm-full-{gcm}-{cfg}-seed{seed}")
                r=json.loads((path/"historical_fit_summary.json").read_text());m=r["models"]["fno"];f=path/m["checkpoint"]
                sha=hashlib.sha256(f.read_bytes()).hexdigest()
                assert sha==m["checkpoint_sha256"] and r["npz_sha256"]==digest and r["gcm"]==gcm
                assert r["density"]==density and r["evaluation_reference_npz_sha256"]==PINNED[gcm]["D0"]
                assert r["seed"]==seed and r["epochs"]==100 and r["tail_weight"]==0 and r["ssp_data_read"] is False
                assert r["optimizer_steps_total"]==11300 and r["budget_type"]=="fixed_optimizer_steps"
                assert r["train_count"]==int(tr.sum()) and r["validation_count"]==240
                ck=torch.load(f,map_location="cpu",weights_only=True)
                assert ck["gcm"]==gcm and ck["training_npz_sha256"]==digest and ck["density"]==density and ck["seed"]==seed and ck["tail_weight"]==0
                assert ck["evaluation_reference_npz_sha256"]==PINNED[gcm]["D0"] and ck["optimizer_steps_total"]==11300 and ck["budget_type"]=="fixed_optimizer_steps"
                assert (ck["model_width"],ck["fno_modes"],ck["fno_depth"])==(w,k,d) and ck["best_epoch"]==m["best_epoch"]
                assert abs(ck["normalization_mean_K"]-mu)<1e-5 and abs(ck["normalization_sd_K"]-sd)<1e-5
                assert np.allclose(ck["training_only_monthly_p95_K"].numpy(),p95,atol=5e-5,rtol=0)
                model=FNO2d(width=w,modes_y=k,modes_x=k,depth=d);model.load_state_dict(ck["state_dict"],strict=True);model.eval()
                with torch.no_grad(): pred=np.concatenate([model(torch.from_numpy(z)).numpy()*sd+mu for z in np.array_split((x[va]-mu)/sd,30)])
                h=score(pred,y[va],times[va],lat,p95)
                assert np.isclose(h["weighted"]["rmse"],m["validation_weighted"]["rmse"],rtol=1e-5)
                models[cfg,seed]=model;norms[cfg,seed]=(mu,sd);hashes[f"{cfg}-{seed}"]=sha;historical[f"{cfg}-{seed}"]=h
    assert len(models)==len(set(hashes.values()))==18
    with np.load(root/"D0.npz",allow_pickle=False) as z: lon=z["longitude_east"]
    configs=tuple(f"{s}-{d}" for s in ("S1","S2") for d in ("D0","D1","D2"))
    report={"gcm":gcm,"source_run":47222473364,"checkpoint_sha256":hashes,"historical":historical,"ssp_used_for_fitting_or_selection":False,"scenarios":{}}
    for scenario in SCENARIOS:
        a,b,yr,t=read_future(manifest["source"],scenario,lat,lon,manifest["native_calendar"])
        predictions={}
        with torch.no_grad():
            for key,model in models.items():
                mu,sd=norms[key];predictions[key]=np.concatenate([model(torch.from_numpy(z)).numpy()*sd+mu for z in np.array_split((a-mu)/sd,9)])
        report["scenarios"][scenario]=evaluate_cohorts(a,b,yr,t,lat,p95,predictions,baseline)
    Path("shift_results.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    for sc,g in report["scenarios"].items():
        print(json.dumps({"scenario":sc,"shift_bootstrap":g["shift_bootstrap"],"matched_baselines":{p:{k:v["weighted"]["rmse"] for k,v in g[p]["models"].items() if k.startswith(("climatology_","linear_anomaly_"))} for p in ("reference","future")}}))
        for cfg in configs:
            keys=[f"{cfg}-seed{s}" for s in (11,22,33)]
            print(json.dumps({"gcm":gcm,"scenario":sc,"config":cfg,**{p:{"rmse":float(np.mean([g[p]["models"][k]["weighted"]["rmse"] for k in keys])),"skill":float(np.mean([g[p]["models"][k]["rmse_skill_vs_persistence"] for k in keys]))} for p in ("reference","future")}}))
        print(json.dumps({"gcm":gcm,"scenario":sc,"baselines":{p:{k:g[p]["models"][k]["weighted"]["rmse"] for k in ("persistence","climatology","linear_anomaly")} for p in ("reference","future")}}))
if __name__=="__main__":main()
