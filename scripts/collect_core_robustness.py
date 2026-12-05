"""Collect the matched three-GCM robustness artifacts; exploratory Holm adjustment.
The family is defined after the initial experiments: 18 comparisons, namely
D2 capacity RMSE/recall and D2-v-D1 recall interaction in six GCM/SSP cases.
The centered-block p approximation is conditional on the three fitted seeds.
Joint seed/block intervals are sensitivity intervals, not adjusted inference.
"""
import csv,json
from pathlib import Path
import numpy as np
def holm(p):
    p=np.asarray(p,float); order=np.argsort(p); out=np.empty(len(p))
    out[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    return out
def main():
    paths={"AWI":"inputs/awi/awi_robustness_results.json",
           "BCC":"inputs/bcc/cross_gcm_robustness_results.json",
           "CAMS":"inputs/cams/cross_gcm_robustness_results.json"}
    rows=[]
    for gcm,path in paths.items():
        a=json.loads(Path(path).read_text())
        for scenario in ("ssp245","ssp585"):
            b=a["bootstrap"][scenario]
            assert b["replicates"]==2000
            for contrast,metric in (("capacity_D2","rmse_K"),("capacity_D2","event_day_recall"),("interaction_D2_D1","event_day_recall")):
                x=b["blocks"]["7"][contrast][metric]; y=b["blocks"]["14"][contrast][metric]
                loo=b["leave_one_out"][contrast][metric]
                assert np.isclose(x["mean"],y["mean"])
                row={"gcm":gcm,"scenario":scenario,"contrast":contrast,"metric":metric,"effect":x["mean"],"p7_approx":x["centered_bootstrap_p_approx"],"p14_approx":y["centered_bootstrap_p_approx"]}
                for length,z in ((7,x),(14,y)):
                    for label,k in (("conditional","percentile_95_CI"),("joint","seed_and_block_sensitivity_95_interval")):
                        row[f"{label}{length}_lo"],row[f"{label}{length}_hi"]=z[k]
                for key in ("omit_seed","omit_summer"):
                    vals=list(loo[key].values())
                    row[key+"_min"]=min(vals);row[key+"_max"]=max(vals)
                    row[key+"_consistent"]=all(np.sign(v)==np.sign(x["mean"]) for v in vals)
                row["seed_effects"]=json.dumps(x["seed_effects"])
                rows.append(row)
    assert len(rows)==18
    for length in (7,14):
        for r,p in zip(rows,holm([r[f"p{length}_approx"] for r in rows])):
            r[f"holm{length}_approx"]=float(p)
    out=Path("results");out.mkdir(exist_ok=True)
    with (out/"core_effects.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/"core_effects.json").write_text(json.dumps(rows,indent=2,allow_nan=False))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,4.6))
    for ax,(contrast,metric,title) in zip(axes,[("capacity_D2","rmse_K","Capacity: RMSE (K)"),("capacity_D2","event_day_recall","Capacity: recall (pp)"),("interaction_D2_D1","event_day_recall","Interaction: recall (pp)")]):
        selected=[r for r in rows if r["contrast"]==contrast and r["metric"]==metric]
        scale=100 if metric=="event_day_recall" else 1
        for i,r in enumerate(selected):
            for label,dy,color in (("conditional",-.10,"#0072B2"),("joint",.10,"#D55E00")):
                lo,hi=r[label+"7_lo"]*scale,r[label+"7_hi"]*scale
                ax.plot([lo,hi],[i+dy,i+dy],color=color,lw=2)
                ax.plot(r["effect"]*scale,i+dy,"o",color=color,ms=4)
        ax.axvline(0,color="0.5",ls="--",lw=1)
        ax.set_yticks(range(len(selected)),[r["gcm"]+" "+r["scenario"].upper() for r in selected]);ax.invert_yaxis();ax.set_title(title);ax.grid(axis="x",alpha=.2)
    from matplotlib.lines import Line2D
    fig.legend([Line2D([0],[0],color="#0072B2"),Line2D([0],[0],color="#D55E00")],["Fixed-seed block interval","Seed + block sensitivity interval"],loc="lower center",ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.10,1,1))
    for ext in ("pdf","png","svg"):fig.savefig(out/f"core_forest.{ext}",dpi=300,bbox_inches="tight")
    print(json.dumps({"comparisons":len(rows),"holm7_below_005":sum(r["holm7_approx"]<.05 for r in rows),"holm14_below_005":sum(r["holm14_approx"]<.05 for r in rows)}))
if __name__=="__main__":main()
