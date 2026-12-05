"""Independent native-grid SSP replay, historical-only checkpoint provenance."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from fit_cross_gcm_density import verify_density,PINNED
from evaluate_awi_density_fixed_ssp import score,summarize_seed_scores,YEARS,SCENARIOS,plan
from audit_cmip6_awi_daily_pairs import contiguous_span,exact_daily_pair_indices
from climate_shift.models import FNO2d
from paired_summer_robustness import paired_bootstrap
from evaluate_awi_summer_events import event_summary
from evaluate_awi_conditional import conditional_diagnostics
from evaluate_awi_mechanistic import spatial_diagnostics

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
        for year in YEARS:
            i,j,a,b=exact_daily_pair_indices(num,(year,5,31),units,cal)
            k,l,a2,b2=exact_daily_pair_indices(num,(year,8,30),units,cal)
            assert b[:10]==f"{year}-06-01" and b2[:10]==f"{year}-08-31" and l-i==92
            assert np.allclose(np.diff(num[i:l+1]),1,rtol=0,atol=1e-8)
            z=np.asarray(v.isel(time=slice(i,l+1),lat=ilat,lon=ilon).transpose("time","lat","lon").values,dtype=np.float32)
            assert z.shape==(93,23,23) and np.isfinite(z).all() and z.min()>150 and z.max()<350
            x.append(z[:-1,None]);y.append(z[1:,None]);yr.extend([year]*92)
            times.extend(np.arange(np.datetime64(f"{year}-06-01"),np.datetime64(f"{year}-09-01"),dtype="datetime64[D]"))
        assert len(times)==276
        return np.concatenate(x),np.concatenate(y),np.array(yr),np.array(times)
    finally: ds.close()

def main():
    p=argparse.ArgumentParser();p.add_argument("--gcm",choices=list(PINNED),required=True);args=p.parse_args();gcm=args.gcm
    torch.set_num_threads(1)
    root=Path("data/native");manifest=json.loads((root/"manifest.json").read_text())
    models={};norms={};hashes={};historical={}
    for density in ("D0","D1","D2"):
        x,y,years,lat,times,tr,va,p95,ref,digest=verify_density(root,gcm,density)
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
                mu,sd=norms[key];predictions[key]=np.concatenate([model(torch.from_numpy(z)).numpy()*sd+mu for z in np.array_split((a-mu)/sd,35)])
        groups={}
        for scope,sel in [("all",np.ones(len(yr),bool))]+[(str(v),yr==v) for v in YEARS]:
            baseline=score(a[sel],b[sel],t[sel],lat,p95)
            groups[scope]={"n_pairs":int(sel.sum()),"persistence":baseline,"models":{cfg:summarize_seed_scores([score(predictions[cfg,s][sel],b[sel],t[sel],lat,p95) for s in (11,22,33)],baseline) for cfg in configs}}
        report["scenarios"][scenario]=groups
        report.setdefault("bootstrap",{})[scenario]=paired_bootstrap(predictions,b,t,yr,lat,p95)
        def diagnostics(z):
            return {"events":event_summary(z,b,t,yr,lat,p95),"conditional":conditional_diagnostics(z,b,t,lat,p95),"spatial":spatial_diagnostics(z,b,lat)}
        report.setdefault("summer",{})[scenario]={"n_pairs":len(t),"persistence":diagnostics(a),"models":{f"{cfg}-{seed}":diagnostics(z) for (cfg,seed),z in predictions.items()}}
    Path("cross_gcm_robustness_results.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    for sc in SCENARIOS:
        print(json.dumps({"gcm":gcm,"scenario":sc,"bootstrap":report["bootstrap"][sc]}))
        for cfg in configs:
            rows=[report["summer"][sc]["models"][f"{cfg}-{s}"] for s in (11,22,33)]
            print(json.dumps({"gcm":gcm,"scenario":sc,"config":cfg,
                "event_day_recall":float(np.mean([r["events"]["event_day_recall"] for r in rows])),
                "event_day_precision":float(np.mean([r["events"]["event_day_precision"] for r in rows])),
                "duration_days":float(np.mean([r["events"]["prediction"]["mean_uncensored_duration_days"] for r in rows])),
                "target_duration_days":rows[0]["events"]["target"]["mean_uncensored_duration_days"],
                "q99_bias_K":float(np.mean([r["spatial"]["distribution"]["q99_bias_K"] for r in rows])),
                "hot_mse_contribution_K2":float(np.mean([sum(v["mse_contribution_K2"] for b,v in r["conditional"].items() if b!="nonhot") for r in rows]))}))
if __name__=="__main__":main()
