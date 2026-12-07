"""Compute-matched density comparison: 113 optimizer updates per validation interval."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from climate_shift.data import load_npz_pairs
from climate_shift.seasonal_extremes import fit_local_monthly_p95, local_monthly_hot_diagnostics
from climate_shift.metrics import latitude_weighted_metrics
from climate_shift.models import FNO2d
import time
import resource

PINNED={
"CAMS-CSM1-0":{"D0":"961d84d0bb8b9663250aa1d1ccf86c599576647d6b74bc4363a7350f0fd9c9f9","D1":"6eca246469e9603668ad67ee354a40bb0853bcd5fed6ff9b8199e5b65ef648b8","D2":"0c28c08b4a161dd727df7434f317098f9b8dfa3fa24c2ae112726fdbc811fa39"},
"BCC-CSM2-MR":{"D0":"15beac1ea6a046741813b8184130666f699f892080fb2e19883c5459359ded36","D1":"56210ac383d0331bb9f7d9a40d3b336c34cba7515226ff5d950f9f137134596b","D2":"3d918824fc969062d79f58fec42fddc7b1f8173988c1949ba15d0df36508fe82"}}
DAYS={"D0":(6,16,26),"D1":(2,6,12,16,22,26),"D2":(2,4,6,9,12,14,16,19,22,24,26,27)}
def verify_density(root,gcm,density):
    root=Path(root)
    m=json.loads((root/"manifest.json").read_text())
    assert m["gcm"]==gcm and m["historical_only"] is True and m["ssp_data_opened"] is False
    assert m["native_shape"]==[23,23]
    assert m["native_calendar"]=={"CAMS-CSM1-0":"gregorian","BCC-CSM2-MR":"noleap"}[gcm]
    assert m["source"]["source_id"]==gcm and "/historical/" in m["source"]["historical"]["store"]
    for d in DAYS:
        sha=hashlib.sha256((root/f"{d}.npz").read_bytes()).hexdigest()
        assert sha==PINNED[gcm][d]==m["datasets"][d]["sha256"]
    with np.load(root/f"{density}.npz",allow_pickle=False) as z,np.load(root/"D0.npz",allow_pickle=False) as b,np.load(root/"D2.npz",allow_pickle=False) as largest:
        for smaller in (b,z):
            lookup={t:i for i,t in enumerate(largest["source_native_time"])}
            assert len(lookup)==3840
            ids=[lookup[t] for t in smaller["source_native_time"]]
            for k in ("X","y","years","months","source_days","source_native_time","target_native_time","source_cf_day_value","target_cf_day_value"):
                assert np.array_equal(smaller[k],largest[k][ids]),k
            for k in ("latitude","longitude_east","monthly_train_p95_K"):
                assert np.array_equal(smaller[k],largest[k]),k
        x=z["X"];y=z["y"];years=z["years"];lat=z["latitude"];months=z["months"];train=years<=2004;val=~train
        n=25*12*len(DAYS[density])
        assert x.shape==y.shape==(n+240,1,23,23) and train.sum()==n and val.sum()==240
        assert years.min()==1980 and years.max()==2014 and np.isfinite(x).all() and np.isfinite(y).all()
        assert np.allclose(z["target_cf_day_value"]-z["source_cf_day_value"],1,rtol=0,atol=1e-8)
        assert z["target_cf_day_value"][train].max()<z["source_cf_day_value"][val].min()
        assert set(z["source_days"][train])==set(DAYS[density])
        assert all(np.sum(train&(months==m))==n//12 and np.sum(val&(months==m))==20 for m in range(1,13))
        assert np.array_equal(x[val],b["X"][b["years"]>=2005]) and np.array_equal(y[val],b["y"][b["years"]>=2005])
        p95=np.stack([np.quantile(b["y"][(b["years"]<=2004)&(b["months"]==m),0],.95,axis=0) for m in range(1,13)]).astype(np.float32)
        assert np.array_equal(p95,z["monthly_train_p95_K"])
        # Month-only diagnostics: synthetic day 15 preserves native month, not calendar chronology.
        times=np.array([np.datetime64(f"{yr:04d}-{mo:02d}-15") for yr,mo in zip(years,months)])
        reference={"gcm":gcm,"source_density":"D0","training_only":True,"targets_per_month":75}
    return x,y,years,lat,times,train,val,p95,reference,PINNED[gcm][density]

def fit_historical(npz, output_dir, seed=11, epochs=2, width=8, modes=4,
                   tail_weight=0.0, batch_size=8, depth=2, gcm=None, density=None, protocol=None):
    started=time.perf_counter()
    assert protocol in ("low","high","cosine_wd") and density=="D2" and epochs==100
    import torch
    if tail_weight!=0 or seed not in (11,22,33): raise ValueError('Density phase uses standard MSE and fixed seeds')
    if (epochs<1 or epochs>100 or (width,modes,depth) not in ((8,4,2),(32,8,4),(64,8,4),(64,12,4),(64,12,6))
            or batch_size<1 or tail_weight not in (0.0,1.0,3.0)):
        raise ValueError("Unexpected unfrozen smoke/training configuration")
    out=Path(output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Refuse to overwrite fitted checkpoints or results")
    x,y,years,latitude,times,train,val,p95,reference,digest=verify_density(npz,gcm,density)
    mu = float(y[train].mean())
    sigma = float(y[train].std())
    if sigma<=1e-8: raise ValueError("Near-zero training standard deviation")
    x_tensor=torch.from_numpy((x-mu)/sigma)
    y_tensor=torch.from_numpy((y-mu)/sigma)
    ids_train=torch.from_numpy(np.flatnonzero(train))
    ids_val=torch.from_numpy(np.flatnonzero(val))
    p95_standard=torch.from_numpy(((p95-mu)/sigma).astype(np.float32))
    month_indices=torch.from_numpy((times.astype("datetime64[M]").astype(int)%12).astype(np.int64))
    torch.set_num_threads(1)
    out.mkdir(parents=True,exist_ok=False) if not out.exists() else None
    summary={
        "status":"historical_only_checkpoint_fit_no_SSP_or_future_forecast",
        "gcm":gcm,"npz_sha256":digest,"seed":seed,"epochs":epochs,
        "tail_weight":tail_weight,"models":{},
        "training_years":[1980,2004],"validation_years":[2005,2014],
        "train_count":int(train.sum()),"density":density,"evaluation_reference_npz_sha256":PINNED[gcm]["D0"],"optimizer_steps_per_epoch":113,"budget_type":"fixed_optimizer_steps","optimizer_steps_total":113*epochs,"validation_count":240,
        "train_only_normalization":{"mean_K":mu,"sd_K":sigma},
        "local_p95_reference":reference,
        "validation_persistence":latitude_weighted_metrics(x[val],y[val],latitude),
        "ssp_data_read":False,"protocol":protocol,
    }
    for name in ("fno",):
        torch.manual_seed(seed)
        assert 2*modes<=min(x.shape[-2:])
        model=FNO2d(width=width,modes_y=modes,modes_x=modes,depth=depth)
        lr={"low":0.0003,"high":0.003,"cosine_wd":0.001}[protocol]
        optimizer=(torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=0.0001) if protocol=="cosine_wd" else torch.optim.Adam(model.parameters(),lr=lr))
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=113*epochs,eta_min=0.00001) if protocol=="cosine_wd" else None
        history=[]
        best_loss=float("inf")
        best_state=None
        best_epoch=None
        if batch_size!=8: raise ValueError("Fixed step design requires batch size 8")
        def stream_batches():
            while True:
                order=ids_train[torch.randperm(len(ids_train))]
                yield from order.split(batch_size)
        batches=stream_batches()
        for epoch in range(1,epochs+1):
            model.train()
            running=0.0
            seen=0
            for _ in range(113):
                b=next(batches)
                seen+=len(b)
                optimizer.zero_grad()
                forecast=model(x_tensor[b])
                squared=(forecast-y_tensor[b]).square()
                if tail_weight:
                    exceed=y_tensor[b,0]>p95_standard[month_indices[b]]
                    weights=1+tail_weight*exceed[:,None].to(squared.dtype)
                    loss=(squared*weights).mean()
                else:
                    loss=squared.mean()
                if not torch.isfinite(loss):
                    raise ValueError(f"{name} nonfinite train loss")
                loss.backward()
                optimizer.step()
                if scheduler is not None: scheduler.step()
                running+=float(loss.detach())*len(b)
            model.eval()
            with torch.no_grad():
                total=0.0
                for b in ids_val.split(32):
                    total+=float((model(x_tensor[b])-y_tensor[b]).square().sum())
                val_loss=total/len(ids_val)/np.prod(y.shape[1:])
            if not np.isfinite(val_loss):
                raise ValueError(f"{name} nonfinite validation MSE")
            history.append({"epoch":epoch,
                            "training_loss_standardized":running/seen,
                            "validation_mse_standardized":val_loss})
            if val_loss < best_loss:
                best_loss=val_loss
                best_epoch=epoch
                best_state={key:value.detach().clone() for key,value in model.state_dict().items()}
        model.load_state_dict(best_state)
        ckpt=out/f"{name}_seed{seed}_weight{int(tail_weight)}.pt"
        torch.save({"protocol":protocol,"gcm":gcm,"state_dict":best_state,"architecture":name,"seed":seed,
                    "tail_weight":tail_weight,"best_epoch":best_epoch,
                    "normalization_mean_K":mu,"normalization_sd_K":sigma,
                    "training_npz_sha256":digest,"train_year_end":2004,
                    "validation_year_end":2014,"evaluation_reference_npz_sha256":PINNED[gcm]["D0"],"density":density,"budget_type":"fixed_optimizer_steps","optimizer_steps_total":113*epochs,"training_only_monthly_p95_K":torch.from_numpy(p95.astype(np.float32)),
                    "model_width":width,"fno_modes":modes,"fno_depth":depth},ckpt)
        # Reload the exact checkpoint and reproduce outputs before reporting skill.
        saved=torch.load(ckpt,map_location="cpu",weights_only=True)
        model.load_state_dict(saved["state_dict"])
        model.eval()
        with torch.no_grad():
            pred=np.concatenate([model(x_tensor[b]).numpy() for b in ids_val.split(32)],axis=0)*sigma+mu
        report={"checkpoint":ckpt.name,"checkpoint_sha256":hashlib.sha256(ckpt.read_bytes()).hexdigest(),
                "parameter_count":sum(p.numel() for p in model.parameters()),
                "real_scalar_parameters":sum(p.numel()*(2 if p.is_complex() else 1) for p in model.parameters()),
                "width":width,"modes":modes,"depth":depth,
                "best_epoch":best_epoch,"best_validation_mse_standardized":best_loss,
                "validation_weighted":latitude_weighted_metrics(pred,y[val],latitude),
                "validation_local_p95":local_monthly_hot_diagnostics(pred,y[val],times[val],p95,latitude),
                "history":history}
        summary["models"][name]=report
    summary["elapsed_seconds"]=time.perf_counter()-started
    summary["peak_rss_kib_linux"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (out/"historical_fit_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    return summary


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",required=True)
    p.add_argument("--output-dir",required=True)
    p.add_argument("--seed",type=int,default=11)
    p.add_argument("--epochs",type=int,default=2)
    p.add_argument("--tail-weight",type=float,default=0.0)
    p.add_argument("--config",choices=["S1","S2"],required=True)
    p.add_argument("--gcm",choices=list(PINNED),required=True)
    p.add_argument("--density",required=True,choices=["D0","D1","D2"])
    p.add_argument("--protocol",choices=["low","high","cosine_wd"],required=True)
    args=p.parse_args()
    width,modes,depth={"S0":(8,4,2),"S1":(32,8,4),"S2":(64,8,4),"S3":(64,12,4),"S4":(64,12,6)}[args.config]
    r=fit_historical(args.input,args.output_dir,seed=args.seed,epochs=args.epochs,
                     tail_weight=args.tail_weight,width=width,modes=modes,depth=depth,gcm=args.gcm,density=args.density,protocol=args.protocol)
    print(json.dumps({"status":r["status"],"seed":r["seed"],"epochs":r["epochs"],
                      "models":{k:{"best_epoch":v["best_epoch"],
                                   "weighted_rmse_K":v["validation_weighted"]["rmse"]}
                                for k,v in r["models"].items()}},indent=2))


if __name__=="__main__":
    main()
