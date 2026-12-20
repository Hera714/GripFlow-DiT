"""Optional decoder calibration. The frozen latent coordinate system is unchanged."""
import json,time,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
import vae15

def calibrate(out,data,device,config):
    gpu=device.type=='cuda'
    if gpu:torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(config['seed'])
    runs=Path(config['runs'])
    base=runs/str(config['vae'])/'vae.pt'
    assert vae15.sha(base)==config['sha256']
    model=vae15.frozen(base,device)
    for sub in (model.start,model.temporal_dec,model.up):sub.train().requires_grad_(True)
    for mod in model.modules():
        if isinstance(mod,nn.Conv2d):mod.to(memory_format=torch.channels_last)
    parts=vae15.clips(data,device)
    for p in parts:
        p['z']=torch.cat([model.encode(x.permute(0,1,4,2,3).float()/255)[0] for x in p['rgb'].split(8)])
    steps,batch=config['steps'],config['batch']
    var=[v for v in model.parameters() if v.requires_grad]
    opt=torch.optim.AdamW(var,lr=.00022,weight_decay=.002,fused=gpu)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00002)
    rec=dict(config=config,parameters=sum(v.numel() for v in var),history=[])
    print('detail_start',rec,flush=True)
    coord=torch.arange(128,device=device)
    tic=time.perf_counter()
    for i in range(1,steps+1):
        p=parts[i%2]
        r=torch.randint(len(p['z']),(batch,1),device=device)
        j=torch.randint(p['z'].shape[1]-3,(batch,1),device=device)+torch.arange(4,device=device)
        x=p['rgb'][r,j].permute(0,1,4,2,3).float()/255
        z=p['z'][r,j]
        label=p['q'][r,j]
        # Object labels only determine spatial loss weights on training frames.
        def window(index,radius):
            v=label[...,index:index+2,None]
            a=torch.exp(-.5*((coord-v)/radius).square())
            return (a[...,1,:,None]*a[...,0,None,:]).unsqueeze(2)
        weight=1+3*window(0,12)+12*window(13,8)+5*window(15,9)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=gpu):
            pred=model.decode(z+torch.randn_like(z)*.045*torch.rand((batch,1,1,1,1),device=device))
        err=pred-x
        pix=(weight*err.abs()).mean()
        gradx=(weight[...,1:]*err.diff(dim=-1).abs()).mean()
        grady=(weight[...,1:,:]*err.diff(dim=-2).abs()).mean()
        loss=pix+.55*(gradx+grady)+.15*err.diff(dim=1).abs().mean()
        loss.backward()
        g=nn.utils.clip_grad_norm_(var,1.)
        opt.step();sch.step()
        if i==1 or i%200==0 or i==steps:
            v=torch.stack([loss,pix,g]).detach().tolist()
            assert all(map(math.isfinite,v))
            elapsed=time.perf_counter()-tic
            result=dict(step=i,loss=v[0],pix=v[1],grad=v[2],seconds=elapsed,frames_s=i*batch*4/elapsed,
                        peak_MiB=torch.cuda.max_memory_allocated()/2**20 if gpu else None)
            rec['history'].append(result)
            print('detail',json.dumps(result),flush=True)
    original=torch.load(base,map_location='cpu',weights_only=True)['model']
    state=model.cpu().state_dict()
    for k,v in original.items():
        if not k.startswith(('up.','start.','temporal_dec.')):assert torch.equal(v,state[k]),k
    with (out/'vae.pt').open('xb') as f:torch.save(dict(model=state),f)
    rec['sha256']=vae15.sha(out/'vae.pt')
    (out/'vae.json').write_text(json.dumps(rec,indent=2))
