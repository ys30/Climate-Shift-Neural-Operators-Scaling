"""Parameter-matched spatial CNN control, same position channels as FNO."""
import torch
from torch import nn
class MatchedCNN(nn.Module):
    def __init__(self,width):
        super().__init__()
        # widths chosen by scalar-parameter matching, not future skill
        self.lift=nn.Conv2d(3,width,1)
        self.blocks=nn.ModuleList([nn.Conv2d(width,width,3,padding=1,dilation=1) for _ in range(8)])
        self.output=nn.Sequential(nn.Conv2d(width,width,1),nn.GELU(),nn.Conv2d(width,1,1))
    def forward(self,x):
        b,_,h,w=x.shape
        yy=torch.linspace(-1,1,h,device=x.device,dtype=x.dtype).view(1,1,h,1).expand(b,1,h,w)
        xx=torch.linspace(-1,1,w,device=x.device,dtype=x.dtype).view(1,1,1,w).expand(b,1,h,w)
        z=self.lift(torch.cat([x,yy,xx],dim=1))
        for layer in self.blocks:
            z=torch.nn.functional.gelu(layer(z)+z)
        return self.output(z)
def matched_width(target):
    # 8*(9w²+w) + lift(3w+w) + output(w²+w+w+1)
    return min(range(8,300),key=lambda w:abs(73*w*w+14*w+1-target))
