"""Independent BCC/CAMS Historical-only nested density export; native CF calendars."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from audit_cmip6_catalog import read_catalog,select_pairs
from audit_cmip6_awi_daily_pairs import contiguous_span,exact_daily_pair_indices
from climate_shift.metrics import latitude_weighted_metrics

DAYS={"D0":(6,16,26),"D1":(2,6,12,16,22,26),"D2":(2,4,6,9,12,14,16,19,22,24,26,27)}
def main():
    import fsspec,xarray as xr
    p=argparse.ArgumentParser()
    p.add_argument("--gcm",choices=["BCC-CSM2-MR","CAMS-CSM1-0"],required=True)
    p.add_argument("--output",required=True)
    args=p.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    rows,sha=read_catalog()
    catalog=select_pairs(rows,sha,max_models=20)
    matches=[r for r in catalog["selected_candidates"] if r["source_id"]==args.gcm]
    assert len(matches)==1
    row=matches[0];store=row["historical"]["store"]
    assert "/historical/" in store and "/day/tas/" in store
    ds=xr.open_zarr(fsspec.get_mapper(store,anon=True,token="anon"),consolidated=True,decode_times=False,chunks=None,mask_and_scale=True)
    try:
        v=ds.tas;assert v.attrs.get("units")=="K" and set(v.dims)=={"time","lat","lon"}
        lat=np.asarray(ds.lat.values,dtype=float);lon=np.asarray(ds.lon.values,dtype=float)%360
        ilat=contiguous_span(lat,25,50);ilon=contiguous_span(lon,235,260)
        lat=lat[ilat];lon=lon[ilon];shape=(len(lat),len(lon))
        assert min(shape)>=16 and np.prod(shape)<2000
        t=ds.time;cal=str(t.attrs.get("calendar",t.encoding.get("calendar","standard")));units=str(t.attrs["units"])
        numeric=np.asarray(t.values,dtype=float);assert np.all(np.diff(numeric)>0) and "days since" in units
        x=[];y=[];years=[];months=[];days=[];src=[];dst=[];ti=[];tj=[]
        for year in range(1980,2015):
            for month in range(1,13):
                for day in DAYS["D2"] if year<=2004 else (8,20):
                    i,j,a,b=exact_daily_pair_indices(numeric,(year,month,day),units,cal)
                    assert a[:10]==f"{year:04d}-{month:02d}-{day:02d}" and b[:7]==a[:7] and np.isclose(numeric[j]-numeric[i],1,atol=1e-8)
                    xx=np.asarray(v.isel(time=i,lat=ilat,lon=ilon).transpose("lat","lon").values,dtype=np.float32)
                    yy=np.asarray(v.isel(time=j,lat=ilat,lon=ilon).transpose("lat","lon").values,dtype=np.float32)
                    assert xx.shape==yy.shape==shape and np.isfinite(xx).all() and np.isfinite(yy).all() and min(xx.min(),yy.min())>150 and max(xx.max(),yy.max())<350
                    x.append(xx[None]);y.append(yy[None]);years.append(year);months.append(month);days.append(day);src.append(a);dst.append(b);ti.append(numeric[i]);tj.append(numeric[j])
        x,y=np.stack(x),np.stack(y);yr=np.array(years);mo=np.array(months);day=np.array(days);tr=yr<=2004;va=~tr
        assert tr.sum()==3600 and va.sum()==240 and np.max(np.array(tj)[tr])<np.min(np.array(ti)[va])
        base=tr & np.isin(day,DAYS["D0"])
        p95=np.stack([np.quantile(y[base&(mo==m),0],.95,axis=0) for m in range(1,13)]).astype(np.float32)
        report={"gcm":args.gcm,"source":row,"catalog_sha256":sha,"native_calendar":cal,"time_units":units,"native_shape":list(shape),"historical_only":True,"ssp_data_opened":False,"datasets":{}}
        arrays={"X":x,"y":y,"years":yr,"months":mo,"source_days":day,"source_native_time":np.array(src),"target_native_time":np.array(dst),"source_cf_day_value":np.array(ti),"target_cf_day_value":np.array(tj)}
        for density,dd in DAYS.items():
            mask=(tr&np.isin(day,dd))|va
            path=out/f"{density}.npz"
            np.savez_compressed(path,**{k:v[mask] for k,v in arrays.items()},latitude=lat,longitude_east=lon,monthly_train_p95_K=p95)
            with np.load(path,allow_pickle=False) as z:
                assert np.array_equal(z["X"][z["years"]>=2005],x[va])
                assert np.array_equal(z["y"][z["years"]>=2005],y[va])
                assert all(np.sum((z["years"]<=2004)&(z["months"]==m))==25*len(dd) for m in range(1,13))
            report["datasets"][density]={"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"train_count":25*12*len(dd),"validation_count":240}
        report["persistence_validation"]=latitude_weighted_metrics(x[va],y[va],lat)
        (out/"manifest.json").write_text(json.dumps(report,indent=2,allow_nan=False))
        print(json.dumps(report,indent=2))
    finally:ds.close()
if __name__=="__main__":main()
