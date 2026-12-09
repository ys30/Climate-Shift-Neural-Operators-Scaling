"""Discover and verify publicly downloadable BCC native fixed land fractions."""
import hashlib,json,urllib.request,urllib.parse
from pathlib import Path
import numpy as np
import xarray as xr
from audit_revision_land_masks import open_store
from audit_cmip6_awi_daily_pairs import contiguous_span
GCM="BCC-CSM2-MR"
def get(url,limit=12_000_000):
    with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"CMIP6-reproducibility-audit/1.0"}),timeout=45) as r:
        b=r.read(limit+1)
        if len(b)>limit: raise ValueError("response too large")
        return b
def main():
    row=json.loads(Path("data/BCC-CSM2-MR/manifest.json").read_text())["source"]
    with open_store(row["historical"]["store"]) as ds:
        lat=np.asarray(ds.lat,dtype=float);lon=np.asarray(ds.lon,dtype=float)%360
    iy=contiguous_span(lat,25,50);ix=contiguous_span(lon,235,260)
    report={"gcm":GCM,"reference":row,"searches":[],"candidates":[],"wdcc_lead":{"url":"https://www.wdc-climate.de/ui/entry?acronym=C6GMBCBCMHRr111Xsftlgn90613","handle":"21.14100/762791de-b897-3623-8a36-941172a64809","access":"registered users; not downloaded"}}
    seen=set()
    for endpoint in ("https://esgf-node.llnl.gov/esg-search/search","https://esgf-data.dkrz.de/esg-search/search","https://esgf.ceda.ac.uk/esg-search/search"):
        q={"project":"CMIP6","source_id":GCM,"variable_id":"sftlf","table_id":"fx","grid_label":row["grid_label"],"type":"File","distrib":"true","format":"application/solr+json","limit":"100"}
        url=endpoint+"?"+urllib.parse.urlencode(q)
        try:
            response=json.loads(get(url));docs=response["response"]["docs"];report["searches"].append({"url":url,"numFound":response["response"]["numFound"]})
        except Exception as e:
            report["searches"].append({"url":url,"error":str(e)});continue
        for d in docs:
            item={"id":d.get("id"),"dataset_id":d.get("dataset_id"),"experiment_id":d.get("experiment_id"),"member_id":d.get("member_id"),"version":d.get("version")}
            for entry in d.get("url",[]):
                parts=entry.split("|")
                if len(parts)<3 or parts[-1]!="HTTPServer" or not parts[0].startswith("https://"):continue
                u=parts[0]
                if u in seen:continue
                seen.add(u)
                item=dict(item,url=u)
                try:
                    raw=get(u);p=Path("candidate.nc");p.write_bytes(raw)
                    with xr.open_dataset(p,decode_times=False) as ds:
                        v=ds.sftlf
                        assert set(v.dims)=={"lat","lon"}
                        assert np.array_equal(np.asarray(ds.lat,dtype=float),lat)
                        assert np.array_equal(np.asarray(ds.lon,dtype=float)%360,lon)
                        assert ds.attrs.get("source_id")==GCM
                        assert ds.attrs.get("grid_label")==row["grid_label"]
                        assert v.attrs.get("units") in ("%","percent","0.01")
                        a=np.asarray(v.transpose("lat","lon"),dtype=float)[iy,ix]
                        assert a.shape==(23,23) and np.isfinite(a).all() and 0<=a.min()<=a.max()<=100
                        member=ds.attrs.get("variant_label")
                        assert member==row["member_id"],(member,row["member_id"])
                        item.update(status="verified_native_grid",sha256=hashlib.sha256(raw).hexdigest(),land_fraction_percent=a.tolist(),same_member=True,experiment_id=ds.attrs.get("experiment_id"),tracking_id=ds.attrs.get("tracking_id"),land_cells_ge50=int((a>=50).sum()))
                    Path("verified_bcc_sftlf.nc").write_bytes(raw)
                except Exception as e:item.update(status="rejected",reason=str(e))
                report["candidates"].append(item)
                if item["status"]=="verified_native_grid":break
            if any(x["status"]=="verified_native_grid" for x in report["candidates"]):break
        if any(x["status"]=="verified_native_grid" for x in report["candidates"]):break
    Path("bcc_land_source_audit.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps({**report,"candidates":[{k:v for k,v in r.items() if k!="land_fraction_percent"} for r in report["candidates"]]}))
if __name__=="__main__":main()
