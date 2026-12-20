"""Conditional rectified flow in frozen video-VAE latents, with axial DiT attention.

Time t=0 is noise, t=1 is data. The network predicts the clean endpoint
and the induced vector field is (endpoint - z_t) / (1-t). Training weights
the conditional flow matching loss by (1-t)^2 plus a small near-data term.
"""
from pathlib import Path
import math, time, json, sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import vae15,action15

def encoder(path,device):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    net=action15.ActionNet()
    net.load_state_dict(ck['model'])
    return net.eval().requires_grad_(False).to(device),ck['scale'],ck['no_action']

def patch(x):
    b,t,c,h,w=x.shape
    return x.view(b,t,c,h//2,2,w//2,2).permute(0,1,3,5,4,6,2).reshape(b,t,64,c*4)
def unpack(x):
    b,t=x.shape[:2]
    return x.view(b,t,8,8,2,2,8).permute(0,1,6,2,4,3,5).reshape(b,t,8,16,16)

class Attention(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.qkv=nn.Linear(d,d*3,bias=False)
        self.proj=nn.Linear(d,d)
    def forward(self,x,temporal):
        b,t,s,d=x.shape
        if temporal:x=x.transpose(1,2)
        n=x.shape[2]
        q,k,v=self.qkv(x).view(-1,n,3,d//32,32).permute(2,0,3,1,4).unbind(0)
        a=F.scaled_dot_product_attention(q,k,v,is_causal=temporal)
        a=self.proj(a.transpose(1,2).reshape_as(x))
        return a.transpose(1,2) if temporal else a

class Block(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.spatial=Attention(d)
        self.temporal=Attention(d)
        self.ff=nn.Sequential(nn.Linear(d,d*3),nn.GELU(approximate='tanh'),nn.Linear(d*3,d))
        self.mod=nn.Linear(d,d*6)
        self.norm=nn.LayerNorm(d,elementwise_affine=False)
        self.gain=nn.Parameter(torch.full((1,1,1,d),.1))
        self.tempgain=nn.Parameter(torch.full((1,1,1,d),.04))
    def forward(self,x,c):
        a,b,g,d,e,h=self.mod(c).unsqueeze(2).chunk(6,-1)
        x=x+(g+self.gain)*self.spatial(self.norm(x)*(1+a)+b,False)
        x=x+self.tempgain*self.temporal(self.norm(x),True)
        return x+(h+self.gain)*self.ff(self.norm(x)*(1+d)+e)

class DiT(nn.Module):
    def __init__(self,d=160,layers=4):
        super().__init__()
        self.register_buffer('center',torch.zeros(1,1,8,16,16))
        self.register_buffer('unit',torch.ones(1,1,8,1,1))
        self.register_buffer('mean',torch.zeros(149))
        self.register_buffer('std',torch.ones(149))
        xy=torch.arange(8,dtype=torch.float32)*16+7.5
        self.register_buffer('grid',torch.stack(torch.meshgrid(xy,xy,indexing='xy'),-1).reshape(1,1,64,1,2))
        self.register_buffer('idx',torch.tensor([0,1,2,3,13,14,15,16,23,24]))
        self.register_buffer('freq',math.pi*torch.arange(1.,9.))
        self.pos=nn.Parameter(torch.randn(1,1,64,d)*.15)
        # Local coordinates of projected landmarks predicted by the action encoder.
        # No RGB overlays, template images, labels or depth maps.
        self.local=nn.Sequential(nn.Linear(5*8,d),nn.SiLU(),nn.Linear(d,d))
        self.input=nn.Linear(64,d)
        self.cond=nn.Sequential(nn.Linear(149+32,d),nn.SiLU(),nn.Linear(d,d),nn.SiLU())
        self.blocks=nn.ModuleList([Block(d) for _ in range(layers)])
        self.head=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d*2),nn.SiLU(),nn.Linear(d*2,32))
    def normalize(self,mu):return (mu-self.center)/self.unit
    def restore(self,z):return z*self.unit+self.center
    def local_features(self,q):
        xy=q.index_select(-1,self.idx).unflatten(-1,(5,2))
        r=(self.grid-xy.unsqueeze(2))/16
        d2=r.square().sum(-1,keepdim=True)
        mask=torch.exp(-d2*.7)
        return torch.cat((r.clamp(-2,2),mask,torch.exp(-d2*3),r*mask,r.square()*mask),-1).flatten(-2)
    def forward(self,z,z0,hq,frame,t):
        b,f=z.shape[:2]
        noise=t.view(b,1,1)*self.freq
        phase=frame.unsqueeze(-1)*self.freq/192
        c=self.cond(torch.cat((((hq-self.mean)/self.std).clamp(-4,4),
             torch.cat((noise.cos(),noise.sin()),-1).expand(-1,f,-1),phase.cos(),phase.sin()),-1))
        x=self.input(torch.cat((patch(z),patch(z0).expand(-1,f,-1,-1)),-1))
        x=x+self.pos+self.local(self.local_features(hq[...,112:]))
        for block in self.blocks:x=block(x,c)
        return unpack(self.head(x)).float()

def noise_like(y,rng):
    # Correlated prior across time, independent pixels and latent channels.
    sample=lambda shape:torch.randn(shape,device=y.device,generator=rng)
    return .8*sample(y[:,:1].shape)+.6*sample(y.shape)

@torch.no_grad()
def cache(data,device,vae,act,none):
    features,labels,_=action15.prepare(no_action=none)
    source=vae15.clips(data,device)
    parts=[]
    for part in source:
        rgb=part.pop('rgb')
        ids,idx=part['id'].long(),part['idx'].long()
        n=len(ids)
        assert (idx[:,0]==0).all() and (idx.diff(dim=1)>0).all()
        assert torch.allclose(labels[ids.cpu()[:,None],idx.cpu()[:,1:]-1],part['q'][:,1:].cpu(),atol=2e-4)
        z=torch.cat([vae.encode(x.permute(0,1,4,2,3).float()/255)[0] for x in rgb.split(8)])
        # Each training origin also contains a verified static open-gripper trace.
        # Its initial frame is used as a zero-motion regularizer, not measured future RGB.
        start=0 if int(ids[0])==0 else 1064
        width=5 if start==0 else 6
        assert ((ids-start)%width==torch.arange(n,device=device)%(width-1)).all()
        static=torch.arange(64,device=device)*width+start+width-1
        assert (labels[static.cpu(),:,13:17]-labels[static.cpu(),:1,13:17]).abs().max()<1e-3
        ids=torch.cat((ids,static))
        idx=torch.cat((idx,idx[::width-1]))
        z=torch.cat((z,z[::width-1,:1].expand(-1,z.shape[1],-1,-1,-1)))
        h,q=act(features[ids.cpu()].to(device))
        cond=torch.cat((h,q),-1)[torch.arange(len(ids),device=device)[:,None],idx[:,1:]-1]
        parts.append(dict(z=z,hq=cond,frame=idx[:,1:]))
        del rgb
    return parts

def fit(out,data,device,config):
    out=Path(out)
    gpu=device.type=='cuda'
    if gpu:torch.cuda.reset_peak_memory_stats()
    seed=config.get('seed',17)
    torch.manual_seed(seed)
    runs=data.parents[1]/'runs' if 'runs' not in config else Path(config['runs'])
    weights=[runs/str(config['vae'])/'vae.pt',runs/str(config['action'])/config['mode']/'action.pt']
    hashes=[vae15.sha(w) for w in weights]
    assert hashes==config['hashes']
    vae=vae15.frozen(weights[0],device)
    act,scale,none=encoder(weights[1],device)
    assert none==(config['mode']=='none')
    parts=cache(data,device,vae,act,none)
    args=dict(d=config.get('width',160),layers=config.get('layers',4))
    model=DiT(**args).to(device)
    z=torch.cat([p['z'].flatten(0,1) for p in parts])
    model.center.copy_(z.mean(0))
    model.unit.copy_((z-model.center[0]).std((0,2,3),keepdim=True).clamp_min(.1))
    ctx=torch.cat([p['hq'].flatten(0,1) for p in parts])
    model.mean.copy_(ctx.mean(0))
    model.std.copy_(ctx.std(0).clamp_min(.005))
    for p in parts:p['z']=model.normalize(p['z'])
    del ctx,z
    steps,batch,clip=config['steps'],config['batch'],config['clip']
    opt=torch.optim.AdamW(model.parameters(),lr=config.get('lr',.00055),weight_decay=.008,fused=gpu)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.000025)
    rng=torch.Generator(device=device).manual_seed(459)
    info=dict(args=args,parameters=sum(p.numel() for p in model.parameters()),rng=459,
              config=config,history=[],unit=model.unit.flatten().tolist())
    print('flow_start',json.dumps(info),flush=True)
    tic=time.perf_counter()
    for i in range(1,steps+1):
        p=parts[int(i%3!=0)]
        r=torch.randint(len(p['z']),(batch,),device=device,generator=rng)[:,None]
        j=torch.randint(p['frame'].size(1)-clip+1,(batch,1),device=device,generator=rng)+torch.arange(clip,device=device)
        hq,frame,y,z0=p['hq'][r,j],p['frame'][r,j],p['z'][r,j+1],p['z'][r,:1].squeeze(1)
        eps=noise_like(y,rng)
        u=torch.rand((batch,1,1,1,1),device=device,generator=rng)
        t=torch.where(u<.12,0.,(u-.12)*(.985/.88))
        xt=eps.lerp(y,t)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=gpu):
            endpoint=model(xt,z0,hq,frame,t)
        v=(endpoint-xt)/(1-t)
        target=y-eps
        w=1+1.5*y.detach().abs().mean(2,keepdim=True).clamp_max(2)
        fm=((v-target).square()*((1-t).square()+.004)*w).mean()
        l1=((endpoint-y).abs()*w).mean()
        delta=(endpoint-y).diff(dim=1).abs().mean()
        loss=fm+.3*l1+.15*delta
        loss.backward()
        grad=nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step();sch.step()
        if i==1 or i%250==0 or i==steps:
            vals=torch.stack((loss,fm,l1,delta,grad)).detach().tolist()
            assert all(math.isfinite(x) for x in vals)
            row=dict(zip(('loss','fm','l1','delta','grad'),vals))
            elapsed=time.perf_counter()-tic
            row.update(step=i,seconds=elapsed,frames_s=i*batch*clip/elapsed,
                       peak_MiB=torch.cuda.max_memory_allocated()/2**20 if gpu else None)
            info['history'].append(row)
            print('flow',json.dumps(row),flush=True)
    with (out/'flow.pt').open('xb') as f:
        torch.save(dict(model=model.state_dict(),args=args,hashes=hashes,seed=seed),f)
    info['sha256']=vae15.sha(out/'flow.pt')
    (out/'flow.json').write_text(json.dumps(info,indent=2))
    return vae,act,scale,none,model.eval()
