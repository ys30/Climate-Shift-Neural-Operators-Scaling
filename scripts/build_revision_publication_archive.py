"""Validate downloaded publication artifacts and build a portable checksummed archive."""
import csv,hashlib,json,platform,sys,zipfile
from pathlib import Path
manifest=json.loads(Path("experiments/revision_publication_artifact_manifest.json").read_text())["entries"]
root=Path("archive");out=Path("revision_release_bundle");out.mkdir(exist_ok=True)
def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()
files=[];fits=[]
for e in manifest:
    p=root/str(e["run"])/e["name"]
    assert p.is_dir(),p
    paths=sorted(x for x in p.rglob("*") if x.is_file());assert paths,p
    if e["kind"]=="fit":
        summaries=list(p.rglob("historical_fit_summary.json"));assert len(summaries)==1,(p,summaries)
        r=json.loads(summaries[0].read_text());architecture="cnn" if e["name"].startswith("revision-cnn-") else "fno"; assert set(r["models"])=={architecture};m=r["models"][architecture]
        ck=summaries[0].parent/m["checkpoint"]
        assert ck.is_file() and digest(ck)==m["checkpoint_sha256"],p
        assert r["ssp_data_read"] is False and r["seed"] in (11,22,33,44,55)
        fits.append({"architecture":architecture,"artifact":e["name"],"run":e["run"],"seed":r["seed"],"checkpoint_sha256":m["checkpoint_sha256"],"training_npz_sha256":r["npz_sha256"],"best_epoch":m["best_epoch"],"historical_rmse":m["validation_weighted"]["rmse"]})
    for x in paths:files.append({"path":str(x.relative_to(root)),"size":x.stat().st_size,"sha256":digest(x),"kind":e["kind"]})
assert len(fits)==165 and len({r["checkpoint_sha256"] for r in fits})==165
assert sum(r["architecture"]=="cnn" for r in fits)==6
assert sum(r["architecture"]=="fno" for r in fits)==159
(out/"file_manifest.json").write_text(json.dumps(files,indent=2))
(out/"fit_inventory.json").write_text(json.dumps(fits,indent=2))
(out/"archive_environment.json").write_text(json.dumps({"python":sys.version,"platform":platform.platform(),"note":"Archive build environment, not original training dependency lock."},indent=2))
# Separate archive by asset type, each ZIP contains relative run/artifact paths.
for kind in ("fit","data","evaluation"):
    with zipfile.ZipFile(out/f"{kind}.zip","w",compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        for row in files:
            if row["kind"]==kind:z.write(root/row["path"],row["path"])
    with zipfile.ZipFile(out/f"{kind}.zip") as z:assert z.testzip() is None
with (out/"SHA256SUMS").open("w") as f:
    for p in sorted(out.iterdir()):
        if p.name!="SHA256SUMS":f.write(f"{digest(p)}  {p.name}\n")
print(json.dumps({"verified_fits":len(fits),"asset_count":len(manifest),"files":len(files),"bytes":sum(x["size"] for x in files)}))
