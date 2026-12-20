"""Causal convolutional video beta-VAE. RGB only, no q, masks or renderer in the codec."""
from pathlib import Path
import hashlib,json,time,math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

HASHES={'p10-000-064.npz':'b73fb95e75a1636b78bd83c907d7284b6023628d13099b0b29af548a55883a6a',
        'p14-000-064.npz':'3e3ef2b25e8dc17ba58de15f470fbf583ee6c05660557b742f7e50e659448785'}
def sha(f):
    h=hashlib.sha256()
    with Path(f).open('rb') as r:
        for b in iter(lambda:r.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def clips(data,device):
    parts=[]
    for name,digest in HASHES.items():
        f=Path(data)/name
        assert sha(f)==digest
        with np.load(f) as z:
            assert set(np.unique(z['seed']))==set(range(90000,90064) if name.startswith('p10') else range(111000,111064))
            parts.append({k:torch.as_tensor(z[k],device=device) for k in z.files})
    return parts

class Res(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.net=nn.Sequential(nn.GroupNorm(8,n),nn.SiLU(),nn.Conv2d(n,n,3,padding=1),
                               nn.GroupNorm(8,n),nn.SiLU(),nn.Conv2d(n,n,3,padding=1))
    def forward(self,x):return x+self.net(x)
class Causal(nn.Module):
    """Two-tap causal time convolution on spatial feature maps, no future padding."""
    def __init__(self,n):
        super().__init__()
        self.mix=nn.Conv3d(n,n,(2,1,1))
        self.norm=nn.GroupNorm(8,n)
        self.gain=nn.Parameter(torch.full((1,n,1,1),.04))
    def forward(self,x,b,t):
        h=F.silu(self.norm(x)).view(b,t,*x.shape[1:]).transpose(1,2)
        z=self.mix(torch.cat((h[:,:,:1],h),dim=2)).transpose(1,2).reshape_as(x)
        return x+self.gain*z
class VideoVAE(nn.Module):
    latent_channels=8
    def __init__(self):
        super().__init__()
        self.register_buffer('mean_rgb',torch.zeros(1,3,128,128))
        self.down=nn.Sequential(nn.PixelUnshuffle(2),nn.Conv2d(12,32,3,padding=1),Res(32),
              nn.Conv2d(32,48,4,2,1),Res(48),nn.Conv2d(48,64,4,2,1),Res(64))
        self.temporal_enc=Causal(64)
        self.stats=nn.Sequential(nn.GroupNorm(8,64),nn.SiLU(),nn.Conv2d(64,16,3,padding=1))
        self.start=nn.Conv2d(8,64,3,padding=1)
        self.temporal_dec=Causal(64)
        self.up=nn.Sequential(Res(64),Res(64),nn.Conv2d(64,48*4,3,padding=1),nn.PixelShuffle(2),
                    Res(48),nn.Conv2d(48,32*4,3,padding=1),nn.PixelShuffle(2),Res(32),
                    nn.Conv2d(32,12,3,padding=1),nn.PixelShuffle(2))
    def encode(self,x):
        b,t=x.shape[:2]
        f=self.down(((x.flatten(0,1)-self.mean_rgb)*4).contiguous(memory_format=torch.channels_last))
        s=self.stats(self.temporal_enc(f,b,t)).float().reshape(b,t,16,16,16)
        mu,lv=s.chunk(2,dim=2)
        return mu,(lv-5).clamp(-12,2)
    def decode(self,z):
        b,t=z.shape[:2]
        f=self.start(z.flatten(0,1).contiguous(memory_format=torch.channels_last))
        y=self.up(self.temporal_dec(f,b,t).contiguous(memory_format=torch.channels_last)).float()
        return (self.mean_rgb+y*.25).reshape(b,t,3,128,128)
    def forward(self,x):
        mu,lv=self.encode(x)
        z=mu+torch.randn_like(mu)*(lv*.5).exp()
        return self.decode(z),.5*(mu.square()+lv.exp()-1-lv).mean()

def loss_terms(x,pred,mean):
    err=pred-x
    # Fixed-camera moving region weighting derived from training images alone.
    change=(x-mean).abs().amax(dim=2,keepdim=True)
    w=1+3*(change>.10).float()
    l1=(err.abs()*w).mean()
    edge=err.diff(dim=-1).abs().mean()+err.diff(dim=-2).abs().mean()
    dv=err.diff(dim=1).abs().mean()
    return l1+.24*edge+.16*dv
def fit(out,data,device,steps=4600,batch=12,clip=4,seed=17):
    out=Path(out);device=torch.device(device)
    gpu=device.type=='cuda'
    torch.manual_seed(seed)
    if gpu:torch.cuda.reset_peak_memory_stats()
    parts=clips(data,device)
    net=VideoVAE().to(device)
    for m in net.modules():
        if isinstance(m,nn.Conv2d):m.to(memory_format=torch.channels_last)
    with torch.no_grad():
        # Unconditional per-pixel mean, never selected by trajectory or by action.
        rgb=torch.cat([p['rgb'].flatten(0,1) for p in parts])
        mean=rgb.sum(0,dtype=torch.float32)/(len(rgb)*255)
        net.mean_rgb.copy_(mean.permute(2,0,1))
        del rgb
    opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.002,fused=gpu)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00004)
    info=dict(steps=steps,batch=batch,clip=clip,seed=seed,kl=.00011,sources=HASHES,
              time_stride='stored, variable elapsed time, 1 latent per available image',
              parameters=sum(p.numel() for p in net.parameters()),history=[])
    print('vae_start',info,flush=True)
    tic=time.perf_counter()
    for i in range(1,steps+1):
        r=parts[i%2]['rgb']
        row=torch.randint(len(r),(batch,),device=device)
        j=torch.randint(r.shape[1]-clip+1,(batch,1),device=device)+torch.arange(clip,device=device)
        x=r[row[:,None],j].permute(0,1,4,2,3).float()/255
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=gpu):
            y,kl=net(x)
            recon=loss_terms(x,y,net.mean_rgb)
            loss=recon+info['kl']*kl
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step();sched.step()
        if i==1 or i%300==0 or i==steps:
            vals=torch.stack([loss,recon,kl,-10*torch.log10((x-y.detach().clamp(0,1)).square().mean()),grad]).detach().tolist()
            assert all(math.isfinite(v) for v in vals)
            elapsed=time.perf_counter()-tic
            row=dict(zip(('loss','recon','kl','psnr','grad'),vals))
            row.update(step=i,seconds=elapsed,frames_s=i*batch*clip/elapsed,
                       peak_MiB=torch.cuda.max_memory_allocated()/2**20 if gpu else None)
            info['history'].append(row)
            print('vae',json.dumps(row),flush=True)
    with (out/'vae.pt').open('xb') as f:torch.save(dict(model=net.cpu().state_dict()),f)
    info['sha256']=sha(out/'vae.pt')
    (out/'vae.json').write_text(json.dumps(info,indent=2))
    return net

def frozen(path,device):
    model=VideoVAE()
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'])
    return model.eval().requires_grad_(False).to(device)
