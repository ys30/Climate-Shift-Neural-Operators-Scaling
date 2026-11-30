import json, time
import torch
from climate_shift.models import FNO2d

torch.set_num_threads(1)
torch.manual_seed(11)
results=[]
for name,w,m,d in [('S0',8,4,2),('S1',32,8,4)]:
    model=FNO2d(width=w,modes_y=m,modes_x=m,depth=d)
    x=torch.randn(8,1,26,27)
    y=torch.randn_like(x)
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    start=time.perf_counter()
    for _ in range(2):
        opt.zero_grad()
        pred=model(x)
        assert pred.shape==y.shape
        loss=(pred-y).square().mean()
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        opt.step()
    results.append(dict(config=name,width=w,modes=m,depth=d,parameter_elements=sum(p.numel() for p in model.parameters()),real_scalar_parameters=sum(p.numel()*(2 if p.is_complex() else 1) for p in model.parameters()),seconds=time.perf_counter()-start,synthetic_only=True))
print(json.dumps(results,indent=2))
with open('smoke.json','w') as f: json.dump(results,f,indent=2)
