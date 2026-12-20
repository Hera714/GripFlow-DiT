"""Tune only the unchanged VAE decoder on frozen DiT rollout latents and training RGB."""
import json,time,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import vae15,flow15,predict15,action15

@torch.no_grad()
def prepare(models,parts,device,seed,small=False):
    """Evaluate exactly 4 Euler steps on causal 12-frame windows. Only train x0 and commands."""
    from training.inputs import training_tensors
    vae,act,scale,none,net=models
    assert not none
    train=training_tensors()
    batches=[]
    for j,p in enumerate(parts):
        width=4+j
        count=1 if small else 64
        n=width*count
        ids=p['id'][:n].long()
        start=0 if j==0 else 1064
        assert torch.equal(ids,torch.arange(count*(width+1),device=device).view(count,-1)[:,:-1].flatten()+start)
        # Add a small amount of stationary regularization using the actually executed open arm commands.
        static=start+torch.arange(count,device=device)*(width+1)+width
        assert (train['q'][static.cpu(),:,13:17]-train['q'][static.cpu(),:1,13:17]).abs().max()<.001
        rgb=p['rgb'][:n].unflatten(0,(count,width))
        assert torch.equal(rgb[:,:,0],rgb[:,:1,0].expand(-1,width,-1,-1,-1))
        rgb=torch.cat([rgb,rgb[:,:1,:1].expand(-1,1,rgb.size(2),-1,-1,-1)],dim=1).flatten(0,1)
        ids=torch.cat([ids.reshape(count,width),static[:,None]],1).flatten()
        steps=p['idx'][:n:width].long()[:,1:].repeat_interleave(width+1,0)
        assert torch.equal(p['idx'][:n,1:].long(),steps.view(count,width+1,-1)[:,:width].flatten(0,1))
        assert (steps.diff(dim=1)>0).all() and steps.min()>=1 and steps.max()<=192
        qref=train['q'][ids.cpu()].to(device)
        # Never condition the generator on qref. It supplies training loss weights alone.
        first=rgb[::width+1,0].cpu().numpy()
        a=train['a'][ids.cpu()].reshape(count,width+1,192,7).numpy()
        conds=[]
        for x,commands in zip(first,a):
            conds.append(action15.features(x,commands,scale))
        h,q=act(torch.cat(conds).to(device))
        hq=torch.cat([h,q],-1)
        mu=vae.encode(rgb[:,0:1].permute(0,1,4,2,3).float()/255)[0]
        norm=net.normalize(mu)
        frames=torch.arange(1,193,device=device)
        chunks=16
        latents=[]
        t0=time.perf_counter()
        for index in range(0,len(ids),width+1):
            # Each origin has independent training noise, shared between its actions.
            rng=torch.Generator(device="cpu").manual_seed(seed+int(p['seed'][index//(width+1)*width]))
            prior=flow15.noise_like(torch.empty(1,192,8,16,16),rng).to(device)
            b=width+1
            z=prior.expand(b,-1,-1,-1,-1).reshape(b*chunks,12,8,16,16)
            sl=slice(index,index+b)
            firstz=norm[sl].repeat_interleave(chunks,0)
            cond=hq[sl].reshape(b*chunks,12,149)
            tick=frames.expand(b,-1).reshape(b*chunks,12)
            for k in range(4):
                t=torch.full((b*chunks,1,1,1,1),k/4,device=device)
                y=net(z,firstz,cond,tick,t)
                z=z+((y-z)/(1-t))/4
            dense=torch.cat((mu[sl],net.restore(z).reshape(b,192,8,16,16)),dim=1)
            at=steps[sl][...,None]+torch.tensor([-1,0],device=device)
            latents.append(dense[torch.arange(b,device=device)[:,None,None],at])
        z=torch.cat(latents).flatten(0,1)
        qnow=qref[torch.arange(len(ids),device=device)[:,None],steps].flatten(0,1)
        q0=qref[:,:1].expand(-1,steps.size(1),-1).flatten(0,1)
        image=rgb[:,1:].flatten(0,1)
        moved=(qnow[:,13:15]-q0[:,13:15]).norm(dim=1)>16
        assert torch.isfinite(z).all() and len(z)==len(qnow)==len(image)
        batches.append(dict(z=z,truth=image,q=qnow,q0=q0,moved=torch.nonzero(moved).flatten()))
        print('train_rollout',j,len(z),int(moved.sum()),time.perf_counter()-t0,flush=True)
    return batches

def decode_last(m,z):
    # Equivalent to m.decode(z)[:, -1], avoiding backpropagation through unused spatial outputs.
    b=len(z)
    x=m.start(z.flatten(0,1).contiguous(memory_format=torch.channels_last))
    f=m.temporal_dec(x,b,2)[1::2].contiguous(memory_format=torch.channels_last)
    return m.mean_rgb+.25*m.up(f).float()

def losses(y,x,q,q0,coord,cfg):
    def window(pos,r):
        g=torch.exp(-.5*((coord-pos[:,:,None])/r).square())
        return (g[:,1,:,None]*g[:,0,None,:])[:,None]
    vacated=(q[:,13:15]-q0[:,13:15]).norm(dim=1)>16
    old=window(q0[:,13:15],7)*vacated[:,None,None,None]
    w=1+4*window(q[:,:2],13)+12*window(q[:,13:15],8)+6*window(q[:,15:17],9)+cfg['clear']*old
    err=y-x
    pix=(w*err.abs()).mean()
    # High-frequency targets use physical image gradients, including the now-exposed tabletop.
    gx=lambda v:v[...,1:,1:]-v[...,1:,:-1]
    gy=lambda v:v[...,1:,1:]-v[...,:-1,1:]
    edge=(w[...,1:,1:]*(gx(err).abs()+gy(err).abs())).mean()
    def power(v):
        g=torch.cat((gx(v),gy(v)),dim=1)
        return (F.avg_pool2d(g.square(),4,4)+1e-6).sqrt()
    contrast=(F.avg_pool2d(w,4,4)[:,:,:31,:31]*(power(y)-power(x)).abs()).mean()
    loss=pix+cfg['edge']*edge+cfg['contrast']*contrast
    return loss,pix,edge,contrast

def fit(out,data,device,cfg,small=False):
    runs=Path(cfg['runs'])
    gpu=device.type=='cuda'
    if gpu:torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(cfg['seed'])
    started=time.perf_counter()
    for k,digest in cfg['weights'].items():assert vae15.sha(runs/k)==digest,k
    models=predict15.load(runs,53021,device,53022)
    vae=models[0]
    parts=prepare(models,vae15.clips(data,device),device,cfg['rollout_seed'],small)
    # Only spatial reconstruction layers and the decoder's causal convolution train.
    for mod in (vae.start,vae.temporal_dec,vae.up):mod.train().requires_grad_(True)
    for m in vae.modules():
        if isinstance(m,nn.Conv2d):m.to(memory_format=torch.channels_last)
    params=[v for v in vae.parameters() if v.requires_grad]
    assert sum(v.numel() for v in params)==391404
    steps,batch=cfg['steps'],cfg['batch']
    opt=torch.optim.AdamW(params,lr=cfg['lr'],weight_decay=.002,fused=gpu)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=cfg['lr']*.08)
    rng=torch.Generator(device=device).manual_seed(459)
    coord=torch.arange(128,device=device)
    rec=dict(config=cfg,parameters=391404,torch=str(torch.__version__),history=[],setup_s=time.perf_counter()-started)
    def rand(n,k):return torch.randint(n,(k,),device=device,generator=rng)
    start=time.perf_counter()
    for step in range(1,steps+1):
        part=parts[int(step%3!=0)]
        pool=part['moved']
        extra=batch//cfg['oversample'] if len(pool) else 0
        r=rand(len(part['z']),batch-extra)
        if extra:r=torch.cat((r,pool[rand(len(pool),extra)]))
        z=part['z'][r]
        x=part['truth'][r].permute(0,3,1,2).float()/255
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=gpu):
            y=decode_last(vae,z)
        if step==1:
            with torch.no_grad():
                err=(decode_last(vae,z[:2])-vae.decode(z[:2])[:,1]).abs().max()
                assert err < (.005 if gpu else .0001),err
                rec['last_decode_max_error']=float(err)
        loss,pix,edge,power=losses(y,x,part['q'][r],part['q0'][r],coord,cfg)
        loss.backward()
        grad=nn.utils.clip_grad_norm_(params,1.)
        opt.step();sch.step()
        if step%250==0 or step==1 or step==steps:
            vals=torch.stack((loss,pix,edge,power,grad)).detach().tolist()
            assert all(math.isfinite(x) for x in vals)
            elapsed=time.perf_counter()-start
            item=dict(zip(('loss','pix','edge','contrast','grad'),vals))
            item.update(step=step,seconds=elapsed,frames_s=batch*step/elapsed,
                        peak_MiB=torch.cuda.max_memory_allocated()/2**20 if gpu else None)
            rec['history'].append(item)
            print('detail16',json.dumps(item),flush=True)
    base=torch.load(runs/'53022/vae.pt',map_location='cpu',weights_only=True)['model']
    new=vae.cpu().state_dict()
    for k,v in new.items():
        if not k.startswith(('start.','temporal_dec.','up.')):assert torch.equal(v,base[k]),k
    with (out/'vae.pt').open('xb') as f:torch.save(dict(model=new),f)
    rec.update(sha256=vae15.sha(out/'vae.pt'))
    (out/'vae.json').write_text(json.dumps(rec,indent=2))
