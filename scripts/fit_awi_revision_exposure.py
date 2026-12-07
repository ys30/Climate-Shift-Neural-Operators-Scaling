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

REQUIRED_SHA = "ac0a354032836c5de5463b122d26fad2270fd5ba2ebb48f43074105c8ce7b914"


DENSITY = {
    "D1": (1800, "250fde8d9266d1f51fdcf769e8e21d056bf5ea9a865c28a5260398b150494afc", (2,6,12,16,22,26)),
    "D2": (3600, "ff3c434ff3d27f25194e6c7371f0e31d78a42b4645b64fcd98f505d9ac0a4896", (2,4,6,9,12,14,16,19,22,24,26,27)),
}

def verify_density(npz, d0, density):
    from fit_awi_scaling import verify_historical_only
    n, expected_sha, expected_days = DENSITY[density]
    base = verify_historical_only(d0)
    x0,y0,yr0,lat0,t0,tr0,va0,p95,reference,digest0=base
    digest=hashlib.sha256(Path(npz).read_bytes()).hexdigest()
    assert digest==expected_sha
    x,y,years=load_npz_pairs(npz)
    with np.load(npz,allow_pickle=False) as z, np.load(d0,allow_pickle=False) as b:
        source=z["source_times"]; target=z["target_times"]; latitude=z["latitude"]
        lookup={t:i for i,t in enumerate(source)}
        assert len(lookup)==len(source)==n+240
        ids=[lookup[t] for t in b["source_times"]]
        for k in ("X","y","years","source_times","target_times"):
            assert np.array_equal(b[k],z[k][ids]),k
    assert np.array_equal(latitude,lat0)
    assert x.shape==y.shape==(n+240,1,26,27)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    assert years.min()==1980 and years.max()==2014
    train=years<=2004; val=years>=2005
    assert train.sum()==n and val.sum()==240
    assert np.all(target-source==np.timedelta64(1,"D"))
    assert target[train].max()<source[val].min()
    assert np.array_equal(x[val],x0[va0]) and np.array_equal(y[val],y0[va0])
    assert np.array_equal(target[val],t0[va0])
    days=(source.astype("datetime64[D]")-source.astype("datetime64[M]")).astype(int)+1
    assert set(days[train])==set(expected_days)
    months=target.astype("datetime64[M]").astype(int)%12+1
    assert all(np.sum(train & (months==m))==n//12 for m in range(1,13))
    return x,y,years,latitude,target,train,val,p95,reference,digest

def fit_historical(npz, output_dir, seed=11, epochs=2, width=8, modes=4,
                   tail_weight=0.0, batch_size=8, depth=2, d0=None, density=None, arm=None):
    started=time.perf_counter()
    import torch
    if tail_weight!=0 or seed not in (11,22,33): raise ValueError('Density phase uses standard MSE and fixed seeds')
    if (epochs<1 or epochs>100 or (width,modes,depth) not in ((8,4,2),(32,8,4),(64,8,4),(64,12,4),(64,12,6))
            or batch_size<1 or tail_weight not in (0.0,1.0,3.0)):
        raise ValueError("Unexpected unfrozen smoke/training configuration")
    out=Path(output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Refuse to overwrite fitted checkpoints or results")
    x,y,years,latitude,times,train,val,p95,reference,digest=verify_density(npz,d0,density)
    assert arm in ("pseudo","long") and density=="D2" and epochs==100
    if arm=="pseudo":
        from fit_awi_scaling import verify_historical_only
        x,y,years,latitude,times,train,val,p95,reference,digest=verify_historical_only(d0)
    updates=113 if arm=="pseudo" else 450
    mu = float(y[train].mean())
    sigma = float(y[train].std())
    if sigma<=1e-8: raise ValueError("Near-zero training standard deviation")
    x_tensor=torch.from_numpy((x-mu)/sigma)
    y_tensor=torch.from_numpy((y-mu)/sigma)
    ids_train=torch.from_numpy(np.flatnonzero(train))
    if arm=='pseudo': ids_train=ids_train.repeat_interleave(4)
    assert len(ids_train)==3600
    ids_val=torch.from_numpy(np.flatnonzero(val))
    p95_standard=torch.from_numpy(((p95-mu)/sigma).astype(np.float32))
    month_indices=torch.from_numpy((times.astype("datetime64[M]").astype(int)%12).astype(np.int64))
    torch.set_num_threads(1)
    out.mkdir(parents=True,exist_ok=False) if not out.exists() else None
    summary={
        "status":"historical_only_checkpoint_fit_no_SSP_or_future_forecast",
        "npz_sha256":digest,"seed":seed,"epochs":epochs,
        "tail_weight":tail_weight,"models":{},
        "training_years":[1980,2004],"validation_years":[2005,2014],
        "train_count":int(train.sum()),"density":"PseudoD2" if arm=="pseudo" else density,"evaluation_reference_npz_sha256":REQUIRED_SHA,"optimizer_steps_per_epoch":updates,"budget_type":"fixed_optimizer_steps","optimizer_steps_total":updates*epochs,"validation_count":240,
        "train_only_normalization":{"mean_K":mu,"sd_K":sigma},
        "local_p95_reference":reference,
        "validation_persistence":latitude_weighted_metrics(x[val],y[val],latitude),
        "ssp_data_read":False,"arm":arm,"nominal_training_entries":3600,"unique_training_pairs":int(train.sum()),
    }
    for name in ("fno",):
        torch.manual_seed(seed)
        model=FNO2d(width=width,modes_y=modes,modes_x=modes,depth=depth)
        optimizer=torch.optim.Adam(model.parameters(),lr=0.001)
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
            for _ in range(updates):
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
        torch.save({"arm":arm,"state_dict":best_state,"architecture":name,"seed":seed,
                    "tail_weight":tail_weight,"best_epoch":best_epoch,
                    "normalization_mean_K":mu,"normalization_sd_K":sigma,
                    "training_npz_sha256":digest,"train_year_end":2004,
                    "validation_year_end":2014,"evaluation_reference_npz_sha256":REQUIRED_SHA,"density":"PseudoD2" if arm=="pseudo" else density,"budget_type":"fixed_optimizer_steps","optimizer_steps_total":updates*epochs,"training_only_monthly_p95_K":torch.from_numpy(p95.astype(np.float32)),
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
    p.add_argument("--config",choices=["S0","S1","S2","S3","S4"],required=True)
    p.add_argument("--d0",required=True)
    p.add_argument("--density",required=True,choices=["D1","D2"])
    p.add_argument("--arm",choices=["pseudo","long"],required=True)
    args=p.parse_args()
    width,modes,depth={"S0":(8,4,2),"S1":(32,8,4),"S2":(64,8,4),"S3":(64,12,4),"S4":(64,12,6)}[args.config]
    r=fit_historical(args.input,args.output_dir,seed=args.seed,epochs=args.epochs,
                     tail_weight=args.tail_weight,width=width,modes=modes,depth=depth,d0=args.d0,density=args.density,arm=args.arm)
    print(json.dumps({"status":r["status"],"seed":r["seed"],"epochs":r["epochs"],
                      "models":{k:{"best_epoch":v["best_epoch"],
                                   "weighted_rmse_K":v["validation_weighted"]["rmse"]}
                                for k,v in r["models"].items()}},indent=2))


if __name__=="__main__":
    main()
