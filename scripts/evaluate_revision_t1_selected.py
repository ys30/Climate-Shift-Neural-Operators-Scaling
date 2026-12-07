"""Independent native-grid SSP replay, historical-only checkpoint provenance."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from fit_cross_gcm_density import verify_density,PINNED
from evaluate_awi_density_fixed_ssp import score,summarize_seed_scores,YEARS,SCENARIOS,plan
from audit_cmip6_awi_daily_pairs import contiguous_span,exact_daily_pair_indices
YEARS=(2030,2050,2080)
from climate_shift.models import FNO2d
from event_duration_sensitivity import compare_events,target_distribution
from revision_decadal_metrics import decadal_metrics
from event_duration_sensitivity import event_summary,target_distribution
from climate_shift.metrics import latitude_weighted_metrics
from reference_shift_metrics import baseline_fit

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
    selection=json.loads(Path("selection/t1_selection.json").read_text())
    assert selection["ssp_data_read"] is False
    choices=selection["choices"]
    frozen=json.loads(Path("experiments/revision_t1_frozen_selection.json").read_text())
    assert all(choices[f"{r['gcm']}/{r['config']}"]["selected"]==r["selected"] for r in frozen["rows"])
    models={};norms={};hashes={};historical={}
    for density in ("D2",):
        x,y,years,lat,times,tr,va,p95,ref,digest=verify_density(root,gcm,density)
        mu=float(y[tr].mean());sd=float(y[tr].std())
        if density=="D2": baseline=baseline_fit(x,y,times,tr)
        for config,(w,k,d) in {"S1":(32,8,4),"S2":(64,8,4)}.items():
            for seed in (11,22,33):
                cfg=f"{config}-{density}"
                selected=choices[f"{gcm}/{config}"]["selected"]
                path=Path(f"inputs/revision-tuning-{selected}-{gcm}-{cfg}-seed{seed}")
                r=json.loads((path/"historical_fit_summary.json").read_text());m=r["models"]["fno"];f=path/m["checkpoint"]
                sha=hashlib.sha256(f.read_bytes()).hexdigest()
                assert sha==m["checkpoint_sha256"] and r["npz_sha256"]==digest and r["gcm"]==gcm
                assert r["protocol"]==selected and any(q["sha256"]==sha and q["gcm"]==gcm and q["config"]==config and q["seed"]==seed and q["protocol"]==selected for q in selection["rows"])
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
    assert len(models)==len(set(hashes.values()))==6
    with np.load(root/"D0.npz",allow_pickle=False) as z: lon=z["longitude_east"]
    configs=tuple(f"{s}-{d}" for s in ("S1","S2") for d in ("D0","D1","D2"))
    report={"gcm":gcm,"source_runs":[47741880014,47760732011],"checkpoint_sha256":hashes,"historical":historical,"ssp_used_for_fitting_or_selection":False,"scenarios":{}}
    report["selected_protocol_evaluation"]={}
    for scenario in SCENARIOS:
        a,b,yr,t,coverage=read_future(manifest["source"],scenario,lat,lon,manifest["native_calendar"])
        predictions={}
        with torch.no_grad():
            for key,model in models.items():
                mu,sd=norms[key];predictions[key]=np.concatenate([model(torch.from_numpy(z)).numpy()*sd+mu for z in np.array_split((a-mu)/sd,35)])
        assert len(yr)==276
        result={}
        for (cfg,seed),z in predictions.items():
            result[f"{cfg}-seed{seed}"]={"rmse_K":latitude_weighted_metrics(z,b,lat)["rmse"],"historical_p95":event_summary(z,b,t,yr,lat,p95,3),"p99_bias_K":target_distribution(z,t,lat,p95)["p99_K"]-target_distribution(b,t,lat,p95)["p99_K"]}
        result["persistence"]={"rmse_K":latitude_weighted_metrics(a,b,lat)["rmse"],"historical_p95":event_summary(a,b,t,yr,lat,p95,3)}
        
        result['coverage']=coverage
        report["selected_protocol_evaluation"][scenario]=result
        print(json.dumps({"gcm":gcm,"scenario":scenario,"result":result}))
    Path("t1_future_results.json").write_text(json.dumps(report,indent=2,allow_nan=False))
if __name__=="__main__":main()
