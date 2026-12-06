"""Render supplementary learning-rate sensitivity from archived verified results."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root=Path("experiments")
h=json.loads((root/"awi_lr_historical_summary.json").read_text())["rows"]
f=json.loads((root/"awi_lr_future_summary.json").read_text())["rows"]
a=json.loads((root/"training_convergence_summary.json").read_text())["groups"]
# Baseline historical RMSE is recovered from the original fit summaries in workflow.
base={}
for p in Path("inputs").glob("*/historical_fit_summary.json"):
    r=json.loads(p.read_text());m=r["models"]["fno"]
    assert r["density"]=="D2" and r["seed"] in (11,22,33) and r["optimizer_steps_total"]==11300
    cfg={32:"S1",64:"S2"}[m["width"]]
    base[cfg,r["seed"]]=m["validation_weighted"]["rmse"]
assert len(base)==6
for (cfg,seed),rmse in base.items():h.append({"config":cfg,"seed":seed,"lr":.001,"rmse":rmse})
rates=[.0003,.001,.003]
def historical(c,lr):
    z=[r["rmse"] for r in h if r["config"]==c and r["lr"]==lr];assert len(z)==3;return np.mean(z)
def future(c,lr,sc,k):
    z=[r[k] for r in f if r.get("config")==f"{c}-lr{lr:g}" and r.get("scenario")==sc];assert len(z)==1;return z[0]
fig,axs=plt.subplots(2,3,figsize=(12,7))
for i,c in enumerate(("S1","S2")):
    color=("#0072B2","#D55E00")[i]
    axs[0,0].plot(rates,[historical(c,l) for l in rates],marker="o",label=c,color=color)
    for j,sc in enumerate(("ssp245","ssp585")):
        axs[0,j+1].plot(rates,[future(c,l,sc,"summer_rmse") for l in rates],marker="o",color=color,label=c)
        for k,ls in (("recall3","-"),("recall5","--")):
            axs[1,j].plot(rates,[100*future(c,l,sc,k) for l in rates],marker="o",ls=ls,color=color,label=f"{c} {k[-1]}-day")
for ax,title in zip(axs.flat[:5],("Historical validation","SSP245 summer","SSP585 summer","SSP245 event recall","SSP585 event recall")):
    ax.set_title(title);ax.set_xscale("log");ax.set_xticks(rates,["0.0003","0.001","0.003"]);ax.set_xlabel("Adam learning rate");ax.grid(alpha=.2)
for ax in axs[0]:ax.set_ylabel("RMSE (K)")
for ax in axs[1,:2]:ax.set_ylabel("Recall (%)")
axs[0,0].legend(frameon=False);axs[1,0].legend(frameon=False,fontsize=8)
l=.0003
vals=[100*(historical("S2",l)/historical("S1",l)-1)]+[100*(future("S2",l,s,k)/future("S1",l,s,k)-1) for k in ("sparse_rmse","summer_rmse") for s in ("ssp245","ssp585")]
ax=axs[1,2];ax.bar(range(5),vals,color=["#0072B2" if v<0 else "#D55E00" for v in vals]);ax.axhline(0,color=".4",lw=.8);ax.set_xticks(range(5),["Hist.","Sparse\n245","Sparse\n585","Summer\n245","Summer\n585"],fontsize=8);ax.set_ylabel("S2 vs S1 RMSE (%)");ax.set_title("Historically selected rate")
for i,ax in enumerate(axs.flat):ax.text(-.13,1.08,chr(97+i),transform=ax.transAxes,fontweight="bold")
fig.tight_layout();out=Path("figures");out.mkdir(exist_ok=True)
for ext in ("pdf","svg","png"):fig.savefig(out/f"fig7_learning_rate.{ext}",dpi=300)
(out/"fig7_values.json").write_text(json.dumps({"historical":[{"config":c,"lr":l,"rmse":float(historical(c,l))} for c in ("S1","S2") for l in rates],"selected_rate_relative_rmse_pct":vals},indent=2))
