"""Revision figures generated from frozen verified result summaries."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
P=Path("figures/revision");P.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"svg.fonttype":"none"})
def load(name):return json.loads(Path("experiments",name+".json").read_text())
def save(fig,name):
    for ext in ("pdf","svg","png"):fig.savefig(P/f"{name}.{ext}",bbox_inches="tight",dpi=300)
    plt.close(fig)
rows=load("revision_common_bootstrap_summary")["rows"]
assert len(rows)==6
labels=[r["gcm"].split("-")[0]+" "+r["scenario"][-3:] for r in rows]
y=np.arange(6)
fig,axes=plt.subplots(1,3,figsize=(10,3.6),sharey=True,layout="constrained")
for ax,(threshold,metric,scale,label) in zip(axes,[("historical_P95","rmse_K",1,"RMSE difference (K)"),("historical_P95","event_day_recall",100,"Historical P95 recall (pp)"),("relative_P95","event_day_recall",100,"Relative P95 recall (pp)")]):
    for i,r in enumerate(rows):
        v=r["result"][threshold]["blocks"]["14"]["capacity_D2"][metric]
        m=v["mean"]*scale;lo,hi=np.array(v["seed_and_block_sensitivity_95_interval"])*scale
        ax.plot([lo,hi],[i,i],color="#0072B2" if lo*hi>0 else "#777777",lw=1.7)
        ax.scatter(np.array(v["seed_effects"])*scale,np.full(5,i)+.13,s=10,color="#999999",alpha=.65)
        ax.plot(m,i,"o",color="#0072B2" if lo*hi>0 else "#555555")
    ax.axvline(0,color="black",ls="--",lw=.8);ax.set_xlabel(label);ax.set_yticks(y,labels)
axes[0].invert_yaxis();
save(fig,"fig1_extended_capacity")
cnn=load("revision_t4_cnn_future_summary")["rows"];exp=load("revision_t2_future_summary")["rows"]
lr=json.loads(Path("lr/lr_sensitivity_results.json").read_text())
fig,axes=plt.subplots(1,2,figsize=(10,3.5),layout="constrained")
for ax,scenario in zip(axes,("ssp245","ssp585")):
    d=next(r["result"] for r in cnn if r["scenario"]==scenario);e=next(r["result"] for r in exp if r["scenario"]==scenario)
    original={f"original-{cfg}-seed{s}":{"event3":{"event_day_recall":lr["scenarios"][scenario]["events"]["3"]["models"][f"{cfg}-lr0.001-seed{s}"]["event_day_recall"]}} for cfg in ("S1","S2") for s in (11,22,33)}
    for i,(name,values,prefix) in enumerate([("Original FNO",original,"original"),("CNN",d,"cnn"),("Pseudo-D2",e,"pseudo"),("D2-long",e,"long")]):
        for j,cfg in enumerate(("S1","S2")):
            vals=np.array([values[f"{prefix}-{cfg}-seed{s}"]["event3"]["event_day_recall"]*100 for s in (11,22,33)])
            x=i+(j-.5)*.3
            ax.scatter(np.full(3,x),vals,color=("#0072B2","#D55E00")[j],s=18,alpha=.55)
            ax.plot(x,vals.mean(),marker="_",markersize=16,mew=2,color=("#0072B2","#D55E00")[j],label=cfg if i==0 else None)
    ax.set_xticks(range(4),["Original FNO","CNN","Pseudo-D2","D2-long"]);ax.set_ylim(0,100);ax.set_title(scenario.upper());ax.set_ylabel("Historical P95 event recall (%)");ax.legend(frameon=False)
save(fig,"fig2_protocol_controls")
land=sorted(load("submission_land_all_gcm_summary")["rows"],key=lambda r:(r["gcm"],r["scenario"]))
fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
for ax,metric in zip(axes,("historical_P95_3","relative_P95_3")):
    for i,r in enumerate(land):
        for j,scope in enumerate(("all","land_ge50","land_fraction")):
            v=r["result"]["spatial_scopes"][scope]["models"]
            delta=np.array([v[f"S2-D2-seed{s}"][metric]["recall"]-v[f"S1-D2-seed{s}"][metric]["recall"] for s in (11,22,33,44,55)])*100
            ax.bar(i+(j-1)*.23,delta.mean(),width=.21,color=("#777777","#0072B2","#009E73")[j],label=scope if i==0 else None)
    ax.set_xticks(range(len(land)),[r["gcm"].split("-")[0]+" "+r["scenario"][-3:] for r in land],rotation=20);ax.axhline(0,color="black",lw=.8);ax.set_ylim(-16,0);ax.set_ylabel("S2 minus S1 recall (pp)");ax.set_title(metric.replace("_P95_3"," P95"));ax.legend(frameon=False,fontsize=7)
save(fig,"fig3_land_sensitivity")
assert len(list(P.glob("*.pdf")))==3
print("revision figure exports complete")
