"""Read-only paired scaling evaluation on original sparse AWI future cohort."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from climate_shift.models import FNO2d
from reference_shift_metrics import REFERENCE_YEARS,FUTURE_YEARS,baseline_fit,evaluate_cohorts
from climate_shift.metrics import latitude_weighted_metrics
from climate_shift.seasonal_extremes import local_monthly_hot_diagnostics
from fit_awi_scaling import verify_historical_only, REQUIRED_SHA
from audit_cmip6_awi_daily_pairs import contiguous_span, exact_daily_pair_indices
YEARS = (2030, 2050, 2080)
DAYS = (8, 20)
SCENARIOS = ("ssp245", "ssp585")
MODEL_NAMES = ("fno", "unet")


def plan():
    return tuple((yr, month, day)
                 for yr in REFERENCE_YEARS+FUTURE_YEARS for month in range(1, 13) for day in DAYS)


def manifest_entry(manifest):
    if manifest.get("status")!="catalog_metadata_only_no_climate_fields_or_transfer_skill":
        raise ValueError("Require archived audited catalog")
    rows=[m for m in manifest.get("selected_candidates",[])
          if (m["source_id"],m["member_id"],m["grid_label"])==
             ("AWI-CM-1-1-MR","r1i1p1f1","gn")]
    if len(rows)!=1:
        raise ValueError("Require exactly one audited AWI model-member-grid")
    for scenario in SCENARIOS:
        url=rows[0][scenario]["store"]
        if (not url.startswith("gs://cmip6/") or
            f"/{scenario}/" not in url or "/day/tas/" not in url):
            raise ValueError("Invalid or unexpected future source")
    return rows[0]


def read_future_once(store, scenario, historical_latitude):
    import fsspec
    import xarray as xr
    if scenario not in SCENARIOS:
        raise ValueError("Invalid scenario")
    mapper=fsspec.get_mapper(store,anon=True,token="anon")
    ds=xr.open_zarr(mapper,consolidated=True,decode_times=False,
                    chunks=None,mask_and_scale=True)
    try:
        v=ds["tas"]
        if v.attrs.get("units")!="K" or set(v.dims)!={"time","lat","lon"}:
            raise ValueError("Expected daily mean Kelvin TAS native grid")
        lat=np.asarray(ds["lat"].values,dtype=float)
        lon=np.asarray(ds["lon"].values,dtype=float)%360
        i_lat=contiguous_span(lat,25,50)
        i_lon=contiguous_span(lon,235,260)
        native_lat=lat[i_lat]
        if (len(native_lat)!=26 or i_lon.stop-i_lon.start!=27
                or not np.allclose(native_lat,historical_latitude,atol=1e-8)):
            raise ValueError("Future native source latitude grid differs from Historical")
        time=ds["time"]
        units=str(time.attrs.get("units",""))
        calendar=str(time.attrs.get("calendar",time.encoding.get("calendar","standard")))
        if calendar!="proleptic_gregorian" or "since" not in units:
            raise ValueError("Unsupported changed native calendar or CF units")
        numeric=np.asarray(time.values,dtype=float)
        x,y,times,yearlist=[],[],[],[]
        for year,month,day in plan():
            i,j,source,target=exact_daily_pair_indices(numeric,(year,month,day),units,calendar)
            if source[:10]!=f"{year:04d}-{month:02d}-{day:02d}" or target[:4]!=str(year):
                raise ValueError("Source/target year or scheduled day mismatch")
            xx=np.asarray(v.isel(time=i,lat=i_lat,lon=i_lon).values,dtype=np.float32)
            yy=np.asarray(v.isel(time=j,lat=i_lat,lon=i_lon).values,dtype=np.float32)
            if xx.shape!=(26,27) or yy.shape!=(26,27) or not np.isfinite(xx).all() or not np.isfinite(yy).all():
                raise ValueError("Future sample shape, bounds or missingness error")
            if min(xx.min(),yy.min())<150 or max(xx.max(),yy.max())>350:
                raise ValueError("Future sample Kelvin out of physically possible range")
            x.append(xx[None]);y.append(yy[None])
            times.append(np.datetime64(target[:10]+"T12:00:00"))
            yearlist.append(year)
        assert len(x)==312
        return (np.stack(x),np.stack(y),
                np.asarray(yearlist,dtype=int),
                np.asarray(times,dtype="datetime64[ns]"))
    finally:
        ds.close()


def score(pred,y,times,lat,p95):
    out=latitude_weighted_metrics(pred,y,lat)
    tail=local_monthly_hot_diagnostics(pred,y,times,p95,latitude=lat)
    return {"weighted":out,"local_p95":tail}


def summarize_seed_scores(scores, baseline):
    if len(scores)!=3:
        raise ValueError("No incomplete seed comparison allowed")
    paths={
        "weighted_rmse_K":("weighted","rmse"),
        "weighted_mae_K":("weighted","mae"),
        "weighted_bias_K":("weighted","bias"),
        "local_p95_recall":("local_p95","hot_recall"),
        "local_p95_precision":("local_p95","hot_precision"),
        "predicted_hot_fraction":("local_p95","predicted_hot_fraction"),
    }
    output={}
    for label,(group,metric) in paths.items():
        values=[s[group][metric] for s in scores]
        if any(v is None or not np.isfinite(v) for v in values):
            raise ValueError(f"Missing or nonfinite SSP metric {label}")
        output[label]={"mean":float(np.mean(values)),
                       "individual":[float(x) for x in values],
                       "sd_across_seeds":float(np.std(values,ddof=1))}
    output["persistence_weighted_rmse_K"]=baseline["weighted"]["rmse"]
    return output



def spatial_diagnostics(pred, truth, lat):
    # Regional grid-index spectrum, not an isotropic physical-wavenumber spectrum.
    p=np.asarray(pred,dtype=np.float64)[:,0]; y=np.asarray(truth,dtype=np.float64)[:,0]
    assert p.shape==y.shape and p.ndim==3
    h,w=p.shape[-2:]
    window=np.hanning(h)[:,None]*np.hanning(w)[None,:]
    def transform(z):
        z=z-z.mean(axis=(-2,-1),keepdims=True)
        return np.fft.fft2(z*window,axes=(-2,-1),norm="ortho")
    fp,fy=transform(p),transform(y)
    radius=np.hypot(np.fft.fftfreq(h)[:,None]*h,np.fft.fftfreq(w)[None,:]*w)
    result={}
    for name,lo,hi in (("low",0,4),("mid",4,8),("high",8,np.inf)):
        mask=(radius>=lo)&(radius<hi)&(radius>0)
        ep=float(np.mean(np.sum(abs(fp[:,mask])**2,axis=1)))
        ey=float(np.mean(np.sum(abs(fy[:,mask])**2,axis=1)))
        ee=float(np.mean(np.sum(abs(fp[:,mask]-fy[:,mask])**2,axis=1)))
        assert ey>0
        result[name]={"predicted_to_target_power":ep/ey,"relative_spectral_error_power":ee/ey,"target_power":ey}
    weights=np.broadcast_to(np.cos(np.deg2rad(lat))[None,:,None],p.shape)
    def quantiles(z):
        z=z.ravel(); wt=weights.ravel(); order=np.argsort(z)
        return np.interp([.5,.95,.99],(np.cumsum(wt[order])-.5*wt[order])/wt.sum(),z[order])
    result["distribution"]={f"q{q}_bias_K":float(v) for q,v in zip((50,95,99),quantiles(p)-quantiles(y))}
    result["distribution"]["spatial_mean_bias_K"]=float(np.average(p-y,weights=weights))
    return result

def conditional_diagnostics(pred, truth, times, lat, p95):
    p=np.asarray(pred,dtype=np.float64)[:,0]; y=np.asarray(truth,dtype=np.float64)[:,0]
    months=times.astype("datetime64[M]").astype(int)%12
    threshold=p95[months]
    wt=np.broadcast_to(np.cos(np.deg2rad(lat))[None,:,None],y.shape)
    hot=y>threshold
    err=p-y
    total=wt.sum()
    # Conditional bins defined only by target exceedance, not by model predictions.
    bins={"nonhot":~hot,"hot_0_2K":hot & (y-threshold<=2),"hot_2_4K":(y-threshold>2)&(y-threshold<=4),"hot_gt4K":y-threshold>4}
    out={}
    for name,mask in bins.items():
        mass=float(wt[mask].sum())
        out[name]={"target_fraction":mass/total,"bias_K":float(np.average(err[mask],weights=wt[mask])) if mass else None,
                   "mse_contribution_K2":float(np.sum(wt[mask]*err[mask]**2)/total),
                   "recall":float(np.average((p[mask]>threshold[mask]),weights=wt[mask])) if mass and name!="nonhot" else None}
    assert np.isclose(sum(v["target_fraction"] for v in out.values()),1)
    assert np.isclose(sum(v["mse_contribution_K2"] for v in out.values()),np.average(err**2,weights=wt))
    return out

def read_contiguous_summer(store, scenario, historical_latitude):
    import fsspec,xarray as xr
    ds=xr.open_zarr(fsspec.get_mapper(store,anon=True,token="anon"),consolidated=True,decode_times=False,chunks=None,mask_and_scale=True)
    try:
        v=ds["tas"]; assert v.attrs.get("units")=="K" and set(v.dims)=={"time","lat","lon"}
        lat=np.asarray(ds.lat.values,dtype=float); lon=np.asarray(ds.lon.values,dtype=float)%360
        ilat=contiguous_span(lat,25,50); ilon=contiguous_span(lon,235,260)
        assert np.allclose(lat[ilat],historical_latitude,atol=1e-8) and ilon.stop-ilon.start==27
        time=ds.time; units=str(time.attrs.get("units","")); cal=str(time.attrs.get("calendar","standard"))
        assert cal=="proleptic_gregorian"
        numeric=np.asarray(time.values,dtype=float)
        xs=[];ys=[];ts=[];yrs=[]
        for year in YEARS:
            i,j,source,target=exact_daily_pair_indices(numeric,(year,5,31),units,cal)
            k,l,source2,target2=exact_daily_pair_indices(numeric,(year,8,30),units,cal)
            assert l-i==92 and target[:10]==f"{year}-06-01" and target2[:10]==f"{year}-08-31"
            assert np.allclose(np.diff(numeric[i:l+1]),numeric[j]-numeric[i],rtol=0,atol=1e-9)
            z=np.asarray(v.isel(time=slice(i,l+1),lat=ilat,lon=ilon).transpose("time","lat","lon").values,dtype=np.float32)
            assert z.shape==(93,26,27) and np.isfinite(z).all() and z.min()>150 and z.max()<350
            xs.append(z[:-1,None]);ys.append(z[1:,None])
            ts.extend(np.arange(np.datetime64(f"{year}-06-01"),np.datetime64(f"{year}-09-01"),dtype="datetime64[D]").astype("datetime64[ns]"))
            yrs.extend([year]*92)
        return np.concatenate(xs),np.concatenate(ys),np.asarray(yrs),np.asarray(ts)
    finally: ds.close()

def event_summary(pred, truth, times, years, lat, p95):
    threshold=p95[times.astype("datetime64[M]").astype(int)%12]
    hot_y=truth[:,0]>threshold; hot_p=pred[:,0]>threshold
    wt=np.broadcast_to(np.cos(np.deg2rad(lat))[:,None],hot_y.shape[1:])
    # Mark days belonging to a run of >=3 days; never join separate summers.
    def events(mask,values):
        event_days=np.zeros_like(mask); counts=0.;dur=0.;intensity=0.;censored=0.
        for year in YEARS:
            ids=np.flatnonzero(years==year); z=mask[ids]; n=len(ids)
            for i in range(z.shape[1]):
                for j in range(z.shape[2]):
                    a=np.flatnonzero(np.diff(np.r_[False,z[:,i,j],False].astype(np.int8))==1)
                    b=np.flatnonzero(np.diff(np.r_[False,z[:,i,j],False].astype(np.int8))==-1)
                    for start,end in zip(a,b):
                        if end-start<3: continue
                        # Boundary-touching events are right/left censored for duration.
                        event_days[ids[start:end],i,j]=True
                        weight=wt[i,j]
                        if start==0 or end==n:
                            censored+=weight; continue
                        counts+=weight;dur+=weight*(end-start)
                        intensity+=weight*float(np.sum(values[ids[start:end],0,i,j]-threshold[ids[start:end],i,j]))
        return event_days,{"weighted_uncensored_event_count":counts,"weighted_censored_event_count":censored,
          "mean_uncensored_duration_days":dur/counts if counts else None,
          "mean_uncensored_event_day_excess_K":intensity/dur if dur else None}
    ey,sy=events(hot_y,truth); ep,sp=events(hot_p,pred)
    w=np.broadcast_to(wt,ey.shape)
    tp=float(w[ey&ep].sum()); ny=float(w[ey].sum()); npred=float(w[ep].sum())
    return {"target":sy,"prediction":sp,"event_day_recall":tp/ny if ny else None,
      "event_day_precision":tp/npred if npred else None,"event_day_fraction_target":ny/w.sum(),"event_day_fraction_prediction":npred/w.sum()}

def main():
    from fit_awi_density import verify_density
    torch.set_num_threads(1)
    d0="data/processed/e1_cmip6_v45_awi_historical.npz"
    x,y,years,lat,times,tr,va,p95,reference,digest=verify_historical_only(d0)
    baseline={'D0':baseline_fit(x,y,times,tr)}
    models={}; hashes={}; norms={}; historical={}
    configs={"S1":(32,8,4),"S2":(64,8,4)}
    for density in ("D1","D2"):
        dx,dy,_,dlat,dtime,dt,_,dp95,_,dsha=verify_density(f"data/dense/awi_{density.lower()}.npz",d0,density)
        baseline[density]=baseline_fit(dx,dy,dtime,dt)
        mu=float(dy[dt].mean()); sd=float(dy[dt].std())
        assert np.array_equal(dlat,lat) and np.array_equal(dp95,p95)
        for config,(w,k,d) in configs.items():
            cfg=f"{config}-{density}"
            for seed in (11,22,33):
                root=Path(f"inputs/awi-density-fixed-full-{cfg}-seed{seed}")
                r=json.loads((root/"historical_fit_summary.json").read_text())
                m=r["models"]["fno"]; path=root/m["checkpoint"]
                sha=hashlib.sha256(path.read_bytes()).hexdigest()
                assert sha==m["checkpoint_sha256"] and r["npz_sha256"]==dsha
                assert r["budget_type"]=="fixed_optimizer_steps" and r["optimizer_steps_total"]==11300
                assert r["density"]==density and r["evaluation_reference_npz_sha256"]==digest
                assert r["train_count"]==int(dt.sum()) and r["validation_count"]==240
                assert r["seed"]==seed and r["epochs"]==100 and r["tail_weight"]==0 and r["ssp_data_read"] is False
                ck=torch.load(path,map_location="cpu",weights_only=True)
                assert ck["training_npz_sha256"]==dsha and ck["seed"]==seed and ck["tail_weight"]==0
                assert ck["budget_type"]=="fixed_optimizer_steps" and ck["optimizer_steps_total"]==11300
                assert ck["density"]==density and ck["evaluation_reference_npz_sha256"]==digest
                assert ck["best_epoch"]==m["best_epoch"]
                assert (ck["model_width"],ck["fno_modes"],ck["fno_depth"])==(w,k,d)
                assert abs(ck["normalization_mean_K"]-mu)<1e-5 and abs(ck["normalization_sd_K"]-sd)<1e-5
                assert np.allclose(ck["training_only_monthly_p95_K"].numpy(),p95,rtol=0,atol=5e-5)
                model=FNO2d(width=w,modes_y=k,modes_x=k,depth=d)
                model.load_state_dict(ck["state_dict"],strict=True); model.eval()
                models[cfg,seed]=model; norms[cfg,seed]=(mu,sd); hashes[f"{cfg}-{seed}"]=sha
                historical[f"{cfg}-{seed}"]={"weighted":m["validation_weighted"],"local_p95":m["validation_local_p95"],"best_epoch":m["best_epoch"],"elapsed_seconds":r["elapsed_seconds"],"peak_rss_kib_linux":r["peak_rss_kib_linux"],"optimizer_steps_per_epoch":r["optimizer_steps_per_epoch"]}
    mu=float(y[tr].mean());sd=float(y[tr].std())
    for config,(w,k,d) in configs.items():
        for seed in (11,22,33):
            prefix="awi-full" if config=="S1" else "awi-s2-full"
            root=Path(f"inputs/{prefix}-{config}-seed{seed}")
            r=json.loads((root/"historical_fit_summary.json").read_text());m=r["models"]["fno"];path=root/m["checkpoint"]
            sha=hashlib.sha256(path.read_bytes()).hexdigest()
            assert sha==m["checkpoint_sha256"] and r["npz_sha256"]==digest
            assert r["seed"]==seed and r["epochs"]==100 and r["tail_weight"]==0 and r["ssp_data_read"] is False
            ck=torch.load(path,map_location="cpu",weights_only=True)
            assert ck["training_npz_sha256"]==digest and ck["seed"]==seed and ck["tail_weight"]==0
            assert (ck["model_width"],ck["fno_modes"],ck["fno_depth"])==(w,k,d)
            assert abs(ck["normalization_mean_K"]-mu)<1e-5 and abs(ck["normalization_sd_K"]-sd)<1e-5
            assert np.allclose(ck["training_only_monthly_p95_K"].numpy(),p95,rtol=0,atol=5e-5)
            model=FNO2d(width=w,modes_y=k,modes_x=k,depth=d);model.load_state_dict(ck["state_dict"],strict=True);model.eval()
            cfg=f"{config}-D0";models[cfg,seed]=model;norms[cfg,seed]=(mu,sd);hashes[f"{cfg}-{seed}"]=sha
    assert len(models)==len(set(hashes.values()))==18
    row=manifest_entry(json.loads(Path("experiments/cmip6_v40_first_two_catalog_triples.json").read_text()))
    report={"gcm":"AWI","checkpoint_sha256":hashes,"ssp_used_for_fitting_or_selection":False,"scenarios":{}}
    for scenario in SCENARIOS:
        a,b,yr,t=read_future_once(row[scenario]["store"],scenario,lat)
        predictions={}
        with torch.no_grad():
            for key,model in models.items():
                mu,sd=norms[key];predictions[key]=np.concatenate([model(torch.from_numpy(z)).numpy()*sd+mu for z in np.array_split((a-mu)/sd,39)])
        report["scenarios"][scenario]=evaluate_cohorts(a,b,yr,t,lat,p95,predictions,baseline)
    Path("shift_results.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    for sc,g in report["scenarios"].items():
        print(json.dumps({"scenario":sc,"shift_bootstrap":g["shift_bootstrap"],"matched_baselines":{p:{k:v["weighted"]["rmse"] for k,v in g[p]["models"].items() if k.startswith(("climatology_","linear_anomaly_"))} for p in ("reference","future")}}))
        for cfg in sorted({k[0] for k in models}):
            keys=[f"{cfg}-seed{s}" for s in (11,22,33)]
            print(json.dumps({"gcm":"AWI","scenario":sc,"config":cfg,**{p:{"rmse":float(np.mean([g[p]["models"][k]["weighted"]["rmse"] for k in keys])),"skill":float(np.mean([g[p]["models"][k]["rmse_skill_vs_persistence"] for k in keys]))} for p in ("reference","future")}}))
        print(json.dumps({"gcm":"AWI","scenario":sc,"baselines":{p:{k:g[p]["models"][k]["weighted"]["rmse"] for k in ("persistence","climatology","linear_anomaly")} for p in ("reference","future")}}))
if __name__=="__main__":main()
