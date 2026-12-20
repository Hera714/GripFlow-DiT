"""CPU single-frame convolutional landmarks. All classes share a trunk."""
import torch
from torch import nn
from torch.nn import functional as F

NAMES=('alphabet_soup','cream_cheese','tomato_sauce','ketchup','basket','wrist')
def detector():
    layers=[]
    for i,j,k,s in [(3,16,4,2),(16,24,4,2),(24,32,3,1),(32,32,3,1),(32,24,3,1)]:
        layers += [nn.Conv2d(i,j,k,s,1,bias=False),nn.BatchNorm2d(j),nn.SiLU()]
    return nn.Sequential(*layers,nn.Conv2d(24,18,1)).to(memory_format=torch.channels_last)

def grid():
    y,x=torch.meshgrid(torch.arange(16),torch.arange(16),indexing='ij')
    return torch.stack((x,y)).flatten(1).T.float()*8+3.5

def shrink(rgb):
    x=torch.from_numpy(rgb).permute(0,3,1,2).float()
    return F.avg_pool2d(x,2).round().byte()

def split(values):
    z=values.reshape(len(values),6,3,-1)
    return z[:,:,0],z[:,:,1:].transpose(2,3)

def decode(values):
    logits,delta=split(values)
    score,i=logits.topk(4,dim=-1)
    pos=delta.gather(2,i[...,None].expand(-1,-1,-1,2))*8+grid()[i]
    near=(pos-pos[:,:,:1]).square().sum(-1)<100
    w=score.masked_fill(~near,-1e9).softmax(-1)
    return (w[...,None]*pos).sum(2),score[:,:,0].sigmoid()
