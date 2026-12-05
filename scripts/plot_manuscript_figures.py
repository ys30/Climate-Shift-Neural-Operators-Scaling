"""Generate manuscript figures from persisted workflow summaries, no manual metrics."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
out=Path("figures");out.mkdir(exist_ok=True)
scs=("ssp245","ssp585")
colors=("#0072B2","#D55E00","#009E73")
def load(name):return json.loads(Path("experiments",name).read_text())
awi=load("awi_scaling_summary.json")["rows"]
summer=load("summer_diagnostics_summary.json")["rows"]
ref=load("reference_shift_summary.json")["results"]
def save(fig,name):
    fig.tight_layout()
    for ext in ("pdf","svg","png"):fig.savefig(out/f"{name}.{ext}",dpi=300,bbox_inches="tight")
    plt.close(fig)
def one(rows,**kw):
    r=[r for r in rows if all(r.get(k)==v for k,v in kw.items())]
    assert len(r)==1,(kw,len(r))
    return r[0]
def sr(g,sc,c):
    return one([r for r in summer if "event_day_recall" in r],gcm=g,scenario=sc,config=c)
def rr(g,sc):return one(ref,gcm=g,sc=sc)
def model(g,sc,c):return one(rr(g,sc)["models"],config=c)
fig,ax=plt.subplots(figsize=(10,4));ax.set_axis_off();ax.set_xlim(0,10);ax.set_ylim(0,4)
for x,title,detail in [(0.2,"Historical training","1980–2004\nD0 / D1 / D2\n900 / 1800 / 3600"),(2.7,"Model selection","2005–2014\n240 pairs\nFrozen checkpoints"),(5.2,"SSP reference","2015–2024\n240 pairs / SSP\nNo tuning"),(7.7,"Future evaluation","2030 / 2050 / 2080\n72 sparse / 276 summer\nNo tuning")]:
    ax.add_patch(FancyBboxPatch((x,1.3),2.1,1.7,boxstyle="round,pad=0.08",fc="#edf2f7",ec="#64748b"));ax.text(x+1.05,2.65,title,ha="center",weight="bold");ax.text(x+1.05,1.95,detail,ha="center",va="center",fontsize=10)
for x in (2.3,4.8,7.3):ax.annotate("",xy=(x+.35,2.1),xytext=(x,2.1),arrowprops={"arrowstyle":"->"})
ax.text(5,.6,"AWI / BCC / CAMS   |   S1 / S2   |   three seeds   |   11,300 optimizer updates",ha="center")
save(fig,"fig1_design")
fig,ax=plt.subplots(1,2,figsize=(9,3.7))
runs=[46557641794,46557641794,46698122200,46713111042,46730156706]
for i,sc in enumerate(scs):
    rows=[one(awi,run=r,scenario=sc,config=f"S{j}") for j,r in enumerate(runs)]
    for a,k in zip(ax,("weighted_rmse_K","local_p95_recall")):
        a.plot(range(5),[r[k] for r in rows],marker="o",label=sc.upper(),color=colors[i]);a.set_xticks(range(5),["S0","S1","S2","S3","S4"]);a.grid(alpha=.2)
ax[0].set_ylabel("Future RMSE (K)");ax[1].set_ylabel("Hot-day recall");ax[0].legend(frameon=False)
save(fig,"fig2_capacity")
fig,axs=plt.subplots(1,2,figsize=(9,3.7),sharey=True)
for ax,sc in zip(axs,scs):
    for i,c in enumerate(("S1","S4")):
        for label,ls in (("Fixed steps","-"),("Fixed epochs","--")):
            vals=[]
            for d in ("D1","D2"):
                run=47037208496 if label=="Fixed steps" else 47141363449 if c=="S4" and d=="D2" else 46961693890
                vals.append(one(awi,run=run,scenario=sc,config=f"{c}-{d}")["weighted_rmse_K"])
            ax.plot([1800,3600],vals,marker="o",ls=ls,color=colors[i],label=f"{c} {label}")
    ax.set_title(sc.upper());ax.set_xlabel("Historical pairs");ax.set_xticks([1800,3600]);ax.grid(alpha=.2)
axs[0].set_ylabel("Future RMSE (K)");axs[1].legend(fontsize=8,frameon=False)
save(fig,"fig3_budget")
fig,axs=plt.subplots(2,3,figsize=(12,6.5),sharex=True)
for i,sc in enumerate(scs):
    for j,g in enumerate(("AWI","BCC","CAMS")):
        ax=axs[i,j];r=rr(g,sc)
        for k,c in enumerate(("S1","S2")):
            ax.plot([900,1800,3600],[model(g,sc,f"{c}-D{d}")["future"]["rmse"] for d in range(3)],marker="o",label=c,color=colors[k])
        ax.plot([900,1800,3600],[r["baseline"]["future"][f"linear_anomaly_D{d}"] for d in range(3)],marker="s",ls="--",color="0.3",label="Linear anomaly")
        ax.set_title(f"{g} {sc.upper()}");ax.grid(alpha=.2)
        if j==0:ax.set_ylabel("Future RMSE (K)")
        if i==1:ax.set_xlabel("Historical pairs")
axs[0,2].legend(frameon=False,fontsize=8)
save(fig,"fig4_cross_gcm")
fig,axs=plt.subplots(1,3,figsize=(12,4))
for i,g in enumerate(("AWI","BCC-CSM2-MR","CAMS-CSM1-0")):
    for j,sc in enumerate(scs):
        for k,c in enumerate(("S1-D2","S2-D2")):
            r=sr(g,sc,c)
            axs[0].bar(i*5+j*2+k*.75,r["event_day_recall"]*100,width=.65,color=colors[k],alpha=1 if j else .55)
            axs[1].bar(i*5+j*2+k*.75,r["event_day_precision"]*100,width=.65,color=colors[k],alpha=1 if j else .55)
for ax,lab in zip(axs[:2],("Event-day recall (%)","Event-day precision (%)")):
    ax.set_xticks([1.4,6.4,11.4],["AWI","BCC","CAMS"]);ax.set_ylabel(lab);ax.grid(axis="y",alpha=.2)
from matplotlib.patches import Patch
axs[0].legend(handles=[Patch(color=colors[0],label="S1"),Patch(color=colors[1],label="S2"),Patch(color="gray",alpha=.55,label="SSP245"),Patch(color="gray",label="SSP585")],fontsize=8,frameon=False)
bins=("nonhot","hot_0_2K","hot_2_4K","hot_gt4K")
for k,c in enumerate(("S1-D2","S4-D2")):
    rows=[one(summer,run=47156580608,scenario="ssp585",config=c,bin=b) for b in bins]
    axs[2].bar(np.arange(4)+(k-.5)*.35,[r["mse_contribution_K2"] for r in rows],width=.35,color=colors[k],label=c)
axs[2].set_xticks(range(4),["Nonhot","0–2 K","2–4 K",">4 K"],rotation=25);axs[2].set_ylabel("MSE contribution (K²)");axs[2].set_title("AWI sparse SSP585");axs[2].legend(frameon=False,fontsize=8)
save(fig,"fig5_extremes")
fig,ax=plt.subplots(figsize=(7,4))
for i,r in enumerate(ref):
    a=r["bootstrap"]["modes"]["month"]["D2"]["rmse_K"];lo,hi=a["joint_seed_95_sensitivity"]
    ax.plot([lo,hi],[i,i],color=colors[0],lw=2);ax.plot(a["mean"],i,"o",color=colors[0])
ax.axvline(0,ls="--",color=".5");ax.set_yticks(range(len(ref)),[r["gcm"]+" "+r["sc"].upper() for r in ref]);ax.invert_yaxis();ax.set_xlabel("Future minus reference capacity RMSE contrast (K)");ax.grid(axis="x",alpha=.2)
save(fig,"figS1_shift")
print("Generated",len(list(out.glob("*"))),"figure files")
