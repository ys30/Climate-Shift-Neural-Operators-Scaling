"""Short historical-only restart equivalence regression, using the actual segmented fitter.
Test-only adaptation of its epoch boundary guard; no production fitter changes.
"""
import inspect,json,tempfile,hashlib
from pathlib import Path
import numpy as np
import torch
import fit_awi_density_segmented as production
import fit_awi_density as uninterrupted

def main():
    # Exercise the original segmented implementation with reduced epoch boundaries.
    source=inspect.getsource(production.fit_historical)
    old='assert epochs==100 and end_epoch in (25,50,75,100) and density=="D2" and (width,modes,depth)==(64,12,6) and batch_size==8'
    assert old in source
    source=source.replace(old,'assert epochs==4 and end_epoch in (2,4) and density=="D2" and (width,modes,depth)==(64,12,6) and batch_size==8')
    source=source.replace('(end_epoch==25)','(end_epoch==2)').replace('end_epoch-25','end_epoch-2')
    namespace=dict(vars(production));exec(compile(source,"test_only_segmented_fitter","exec"),namespace)
    fit=namespace["fit_historical"]
    args=dict(npz="data/dense/awi_d2.npz",d0="data/d0/e1_cmip6_v45_awi_historical.npz",density="D2",seed=11,epochs=4,width=64,modes=12,depth=6,tail_weight=0.,batch_size=8)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        direct=uninterrupted.fit_historical(output_dir=p/"direct",**args)
        fit(output_dir=p/"stage2",end_epoch=2,**args)
        resumed=fit(output_dir=p/"resumed",end_epoch=4,resume=str(p/"stage2"/"resume.pt"),**args)
        a=direct["models"]["fno"];b=resumed["models"]["fno"]
        ca=torch.load(p/"direct"/a["checkpoint"],map_location="cpu",weights_only=True)
        cb=torch.load(p/"resumed"/b["checkpoint"],map_location="cpu",weights_only=True)
        assert ca["state_dict"].keys()==cb["state_dict"].keys()
        delta={k:float((ca["state_dict"][k]-cb["state_dict"][k]).abs().max()) for k in ca["state_dict"]}
        histories=[abs(float(x[field])-float(y[field])) for x,y in zip(a["history"],b["history"]) for field in ("training_loss_standardized","validation_mse_standardized")]
        result={"test":"AWI S4 D2 4 epochs uninterrupted versus 2+2 restart","seed":11,"torch":str(torch.__version__),"numpy":np.__version__,"best_epoch_direct":a["best_epoch"],"best_epoch_resumed":b["best_epoch"],"max_tensor_abs_diff":max(delta.values()),"max_history_abs_diff":max(histories),"rmse_direct":a["validation_weighted"]["rmse"],"rmse_resumed":b["validation_weighted"]["rmse"],"scope":"Short same-runner regression, not a full 100-epoch reproduction or cross-hardware guarantee."}
        print(json.dumps(result));Path("restart_equivalence.json").write_text(json.dumps(result,indent=2))
        assert a["best_epoch"]==b["best_epoch"] and max(delta.values())==0 and max(histories)==0
if __name__=="__main__":main()
