"""Independent native-grid SSP replay, historical-only checkpoint provenance."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from fit_cross_gcm_density import verify_density,PINNED
from evaluate_awi_density_fixed_ssp import score,summarize_seed_scores,YEARS,SCENARIOS,plan
from audit_cmip6_awi_daily_pairs import contiguous_span,exact_daily_pair_indices
YEARS=tuple(range(2020,2091,10))
from climate_shift.models import FNO2d
from event_duration_sensitivity import compare_events,target_distribution
from revision_common_bootstrap import paired_bootstrap
from reference_shift_metrics import baseline_fit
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
        import cftime
        coverage={"store":store,"scenario":scenario,"calendar":cal,"first":str(cftime.num2date(num[0],units,cal)),"last":str(cftime.num2date(num[-1],units,cal)),"available":[],"missing":[]}
        for year in YEARS:
            try:
                i,j,a,b=exact_daily_pair_indices(num,(year,5,31),units,cal)
                k,l,a2,b2=exact_daily_pair_indices(num,(year,8,30),units,cal)
            except ValueError as exc:
                coverage["missing"].append({"year":year,"reason":str(exc)})
                continue
            coverage["available"].append(year)
            assert b[:10]==f"{year}-06-01" and b2[:10]==f"{year}-08-31" and l-i==92
            assert np.allclose(np.diff(num[i:l+1]),1,rtol=0,atol=1e-8)
            z=np.asarray(v.isel(time=slice(i,l+1),lat=ilat,lon=ilon).transpose("time","lat","lon").values,dtype=np.float32)
            assert z.shape==(93,23,23) and np.isfinite(z).all() and z.min()>150 and z.max()<350
            x.append(z[:-1,None]);y.append(z[1:,None]);yr.extend([year]*92)
            times.extend(np.arange(np.datetime64(f"{year}-06-01"),np.datetime64(f"{year}-09-01"),dtype="datetime64[D]"))
        print(json.dumps({"coverage":coverage}),flush=True)
        assert len(times)==92*len(coverage["available"]) and len(times)>0
        return np.concatenate(x),np.concatenate(y),np.array(yr),np.array(times),coverage
    finally: ds.close()

def main():
    p=argparse.ArgumentParser();p.add_argument("--gcm",choices=list(PINNED),required=True);args=p.parse_args();gcm=args.gcm
    torch.set_num_threads(1)
    root=Path("data/native");manifest=json.loads((root/"manifest.json").read_text())
    models={};norms={};hashes={};historical={}
    for density in ("D2",):
        x,y,years,lat,times,tr,va,p95,ref,digest=verify_density(root,gcm,density)
        mu=float(y[tr].mean());sd=float(y[tr].std())
        if density=="D2": baseline=baseline_fit(x,y,times,tr)
        for config,(w,k,d) in {"S1":(32,8,4),"S2":(64,8,4)}.items():
            for seed in (11,22,33,44,55):
                cfg=f"{config}-{density}";path=Path(f"inputs/{'cross-gcm-full' if seed<44 else 'revision-cross-extra'}-{gcm}-{cfg}-seed{seed}")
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
    assert len(models)==len(set(hashes.values()))==10
    with np.load(root/"D0.npz",allow_pickle=False) as z: lon=z["longitude_east"]
    configs=tuple(f"{s}-{d}" for s in ("S1","S2") for d in ("D0","D1","D2"))
    report={"gcm":gcm,"source_runs":[47222473364,47694078737],"checkpoint_sha256":hashes,"historical":historical,"ssp_used_for_fitting_or_selection":False,"scenarios":{}}
    report["five_seed_bootstrap"]={}
    for scenario in SCENARIOS:
        a,b,yr,t,coverage=read_future(manifest["source"],scenario,lat,lon,manifest["native_calendar"])
        predictions={}
        with torch.no_grad():
            for key,model in models.items():
                mu,sd=norms[key];predictions[key]=np.concatenate([model(torch.from_numpy(z)).numpy()*sd+mu for z in np.array_split((a-mu)/sd,35)])
        assert tuple(np.unique(yr))==YEARS and len(t)==736
        relative=p95.copy()
        months=t.astype("datetime64[M]").astype(int)%12
        for m in (5,6,7): relative[m]=np.quantile(b[months==m,0],.95,axis=0)
        result={"historical_P95":paired_bootstrap(predictions,b,t,yr,lat,p95),"relative_P95":paired_bootstrap(predictions,b,t,yr,lat,relative),"relative_threshold_note":"fixed retrospective pooled target threshold; uncertainty in threshold estimation not propagated"}
        assert all(result[k]["replicates"]==4000 for k in ("historical_P95","relative_P95"))
        result['coverage']=coverage
        report["five_seed_bootstrap"][scenario]=result
        print(json.dumps({"gcm":gcm,"scenario":scenario,"result":result}))
    Path("common_bootstrap_results.json").write_text(json.dumps(report,indent=2,allow_nan=False))
if __name__=="__main__":main()
