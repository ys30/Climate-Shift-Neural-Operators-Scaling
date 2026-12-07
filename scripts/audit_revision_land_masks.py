"""Audit native CMIP6 land fraction availability without substituting grids."""
import json,hashlib,urllib.request,io
from pathlib import Path
import pandas as pd
import numpy as np
import xarray as xr
import fsspec
from audit_cmip6_awi_daily_pairs import contiguous_span
URL="https://storage.googleapis.com/cmip6/pangeo-cmip6.csv"
def open_store(store):
    return xr.open_zarr(fsspec.get_mapper(store,anon=True,token="anon"),consolidated=True,decode_times=False,chunks=None)
def main():
    raw=urllib.request.urlopen(URL,timeout=180).read()
    cat=pd.read_csv(io.BytesIO(raw),low_memory=False)
    result={"catalog_url":URL,"catalog_sha256":hashlib.sha256(raw).hexdigest(),"models":{}}
    for gcm in ("AWI-CM-1-1-MR","BCC-CSM2-MR","CAMS-CSM1-0"):
        if gcm.startswith("AWI"):
            m=json.loads(Path("experiments/cmip6_v40_first_two_catalog_triples.json").read_text())
            row=next(x for x in m["selected_candidates"] if x["source_id"]==gcm)
        else:
            row=json.loads(Path(f"data/{gcm}/manifest.json").read_text())["source"]
        store=row["historical"]["store"]
        with open_store(store) as ds:
            lat=np.asarray(ds.lat.values,dtype=float)
            lon=np.asarray(ds.lon.values,dtype=float)%360
        iy=contiguous_span(lat,25,50);ix=contiguous_span(lon,235,260)
        sel=cat[(cat.source_id==gcm)&(cat.variable_id=="sftlf")&(cat.grid_label==row["grid_label"])]
        candidates=[]
        for _,r in sel.iterrows():
            item={k:str(r[k]) for k in ("experiment_id","member_id","grid_label","table_id","zstore","version") if k in r}
            try:
                with open_store(r.zstore) as ds:
                    v=ds.sftlf
                    assert set(v.dims)=={"lat","lon"}
                    assert np.array_equal(np.asarray(ds.lat.values,dtype=float),lat)
                    assert np.array_equal(np.asarray(ds.lon.values,dtype=float)%360,lon)
                    a=np.asarray(v.transpose("lat","lon").values,dtype=float)[iy,ix]
                    assert np.isfinite(a).all()
                    assert v.attrs.get("units") in ("%","percent")
                    assert a.min()>=0 and a.max()<=100
                    item.update(status="verified_native_grid",shape=list(a.shape),land_fraction_percent=a.tolist(),land_cells_ge50=int((a>=50).sum()),positive_land_cells=int((a>0).sum()),same_member=str(r.member_id)==row["member_id"])
            except Exception as e:
                item.update(status="rejected",reason=str(e))
            candidates.append(item)
        result["models"][gcm]={"historical_tas_store":store,"member_id":row["member_id"],"candidates":candidates}
        print(json.dumps({"gcm":gcm,"candidates":[{k:v for k,v in x.items() if k!="land_fraction_percent"} for x in candidates]}),flush=True)
    Path("land_mask_audit.json").write_text(json.dumps(result,indent=2,allow_nan=False))
if __name__=="__main__":main()
