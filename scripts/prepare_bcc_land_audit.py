"""Convert verified ESGF audit to the existing land evaluator schema."""
import json,hashlib
from pathlib import Path
p=Path("land")
r=json.loads((p/"bcc_land_source_audit.json").read_text())
assert r["gcm"]=="BCC-CSM2-MR"
c=[x for x in r["candidates"] if x["status"]=="verified_native_grid" and x["same_member"]]
assert len(c)==1
x=c[0]
assert hashlib.sha256((p/"verified_bcc_sftlf.nc").read_bytes()).hexdigest()==x["sha256"]
assert x["land_cells_ge50"]==427
assert x["experiment_id"]=="hist-resIPO"
x["zstore"]=x["url"] # legacy sorting field; source is NetCDF, not Zarr
x["source_format"]="NetCDF"
(p/"land_mask_audit.json").write_text(json.dumps({"models":{"BCC-CSM2-MR":{"candidates":c}}},indent=2))
