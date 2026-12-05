"""Audit existing fits, without retraining or reading SSP data."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    rows=[];curves={}
    for path in sorted(Path("inputs").glob("*/historical_fit_summary.json")):
        r=json.loads(path.read_text());m=r["models"]["fno"];name=path.parent.name
        assert r["ssp_data_read"] is False and r["epochs"]==100 and r["tail_weight"]==0
        h=m["history"];assert len(h)==100
        train=np.array([x["training_loss_standardized"] for x in h]);val=np.array([x["validation_mse_standardized"] for x in h])
        assert np.isfinite(train).all() and np.isfinite(val).all()
        assert int(np.argmin(val))+1==m["best_epoch"]
        assert np.isclose(val.min(),m["best_validation_mse_standardized"])
        assert hashlib.sha256((path.parent/m["checkpoint"]).read_bytes()).hexdigest()==m["checkpoint_sha256"]
        gcm=r.get("gcm","AWI");density=r.get("density","D0")
        config={32:"S1",64:"S2"}[m["width"]]
        seed=r["seed"];steps=r.get("optimizer_steps_total",11300);assert steps==11300
        row={"gcm":gcm,"density":density,"config":config,"seed":seed,"artifact":name,"real_parameters":m["real_scalar_parameters"],"best_interval":m["best_epoch"],"best_mse":float(val.min()),"final_mse":float(val[-1]),"final_excess_pct":float(100*(val[-1]/val.min()-1)),"best_last_20":bool(m["best_epoch"]>80),"last20_vs_prev20_pct":float(100*(val[-20:].mean()/val[-40:-20].mean()-1)),"train_last20_vs_prev20_pct":float(100*(train[-20:].mean()/train[-40:-20].mean()-1)),"elapsed_seconds":r["elapsed_seconds"],"peak_rss_MiB":r["peak_rss_kib_linux"]/1024,"optimizer_updates":steps,"checkpoint_sha256":m["checkpoint_sha256"]}
        rows.append(row);curves[gcm,density,config,seed]=(train,val)
    assert len(rows)==len(curves)==54,(len(rows),len(curves))
    assert len({r["checkpoint_sha256"] for r in rows})==54
    out=Path("results");out.mkdir(exist_ok=True)
    with (out/"training_audit.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    groups=[]
    fig,axs=plt.subplots(3,3,figsize=(12,9),sharex=True)
    for i,g in enumerate(sorted({r["gcm"] for r in rows})):
        for j,d in enumerate(("D0","D1","D2")):
            ax=axs[i,j]
            for c,color in (("S1","#0072B2"),("S2","#D55E00")):
                a=[r for r in rows if (r["gcm"],r["density"],r["config"])==(g,d,c)]
                assert len(a)==3
                vs=np.stack([curves[g,d,c,s][1] for s in (11,22,33)])
                ax.plot(range(1,101),vs.mean(axis=0),color=color,label=c)
                ax.fill_between(range(1,101),vs.min(axis=0),vs.max(axis=0),color=color,alpha=.12)
                group={"gcm":g,"density":d,"config":c,"best_intervals":[r["best_interval"] for r in a],"late_best_count":sum(r["best_last_20"] for r in a),"final_excess_pct_mean":float(np.mean([r["final_excess_pct"] for r in a])),"late_validation_change_pct_mean":float(np.mean([r["last20_vs_prev20_pct"] for r in a])),"late_training_change_pct_mean":float(np.mean([r["train_last20_vs_prev20_pct"] for r in a])),"elapsed_seconds_mean":float(np.mean([r["elapsed_seconds"] for r in a])),"peak_rss_MiB_mean":float(np.mean([r["peak_rss_MiB"] for r in a]))}
                groups.append(group);print(json.dumps(group))
            ax.set_title(g+" "+d);ax.set_yscale("log");ax.grid(alpha=.15)
            if j==0:ax.set_ylabel("Validation MSE (standardized)")
            if i==2:ax.set_xlabel("Validation interval (113 updates)")
    axs[0,0].legend(frameon=False);fig.tight_layout()
    for ext in ("pdf","svg","png"):fig.savefig(out/f"training_curves.{ext}",dpi=300)
    (out/"training_audit.json").write_text(json.dumps({"rows":rows,"groups":groups,"interpretation":"Late validation trends are diagnostic, not proof of optimization convergence; runner elapsed times are not controlled compute benchmarks."},indent=2))
if __name__=="__main__":main()
