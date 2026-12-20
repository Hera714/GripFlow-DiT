"""Inference uses one RGB observation, a causal command prefix and a shared noise seed."""
from pathlib import Path
import argparse,json,time,zipfile
import numpy as np
import torch
import flow15,vae15,action15

def load(runs,job,device,detail=None):
    dest=runs/str(job)
    ck=torch.load(dest/'flow.pt',map_location='cpu',weights_only=True)
    cfg=json.loads((dest/'flow.json').read_text())
    assert cfg['sha256']==vae15.sha(dest/'flow.pt')
    conf=cfg['config']
    vae=runs/str(conf['vae'])/'vae.pt'
    action=runs/str(conf['action'])/conf['mode']/'action.pt'
    assert [vae15.sha(vae),vae15.sha(action)]==ck['hashes']
    if detail:
        new=runs/str(detail)/'vae.pt'
        rec=json.loads(new.with_suffix('.json').read_text())
        assert rec['sha256']==vae15.sha(new) and rec['config']['sha256']==ck['hashes'][0]
        a,b=[torch.load(p,map_location='cpu',weights_only=True)['model'] for p in (vae,new)]
        for k,v in a.items():
            if not k.startswith(('up.','start.','temporal_dec.')):assert torch.equal(v,b[k])
        vae=new
    act,scale,none=flow15.encoder(action,device)
    net=flow15.DiT(**ck['args'])
    net.load_state_dict(ck['model'])
    return vae15.frozen(vae,device),act,scale,none,net.eval().requires_grad_(False).to(device)

@torch.inference_mode()
def synth(models,x0,a,seed=17,nfe=4,chunk=12,groups=4,shuffle=False,return_latent=False):
    vae,act,scale,none,net=models
    device=net.center.device
    if shuffle:a=a[:,np.random.default_rng(seed).permutation(a.shape[1])]
    n,t=a.shape[:2]
    if none:a=a[:1]
    assert t%chunk==0 and nfe>=1
    h,q=act(action15.features(x0,a,scale,none).to(device))
    cond=torch.cat((h,q),-1)
    first=torch.as_tensor(x0,device=device).permute(2,0,1).float()/255
    mu=vae.encode(first[None,None])[0]
    z0=net.normalize(mu)
    b=len(a)
    # Sample once per source, before branching. Noise is identical across actions.
    rng=torch.Generator(device='cpu').manual_seed(seed)
    noise=flow15.noise_like(torch.empty(1,t,8,16,16),rng).to(device).expand(b,-1,-1,-1,-1)
    frame=torch.arange(1,t+1,device=device).expand(b,-1)
    result=[]
    for i in range(0,t,chunk*groups):
        def select(x):return x[:,i:i+chunk*groups].reshape(-1,chunk,*x.shape[2:])
        z,hq,idx=map(select,(noise,cond,frame))
        tokens=z0.expand(len(z),-1,-1,-1,-1)
        for k in range(nfe):
            u=torch.full((len(z),1,1,1,1),k/nfe,device=device)
            estimate=net(z,tokens,hq,idx,u)
            velocity=(estimate-z)/(1-u)
            z=z+velocity/nfe
        result.append(net.restore(z).reshape(b,-1,8,16,16))
    y=torch.cat(result,1)
    assert torch.isfinite(y).all()
    if return_latent:return y,q
    # The temporal decoder uses exactly one previous latent across window boundaries.
    timeline=torch.cat((mu.expand(b,-1,-1,-1,-1),y),1)
    outputs=[]
    for i in range(0,t,12):
        clip=vae.decode(timeline[:,i:i+13])[:,1:]
        outputs.append(clip.clamp(0,1).mul(255).round().byte())
    pixels=torch.cat(outputs,1).permute(0,1,3,4,2).cpu().numpy()
    rgb=np.concatenate((np.broadcast_to(x0,(b,1,128,128,3)),pixels),axis=1)
    q=q.cpu().numpy()
    if none:rgb,q=rgb.repeat(n,axis=0),q.repeat(n,axis=0)
    return rgb,q

def save(path,**items):
    with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        for name,value in items.items():
            with archive.open(name+'.npy','w') as f:
                np.lib.format.write_array(f,np.ascontiguousarray(value),allow_pickle=False)

def run(args):
    torch.set_num_threads(args.threads)
    device=torch.device(args.device)
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats()
    m=load(args.runs,args.job,device,args.detail)
    with np.load(args.source) as f:
        assert sorted(f.files)==['a','x0']
        xs,aa=f['x0'],f['a']
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    info=dict(args={k:str(v) for k,v in vars(args).items()},torch=str(torch.__version__),
              sha=vae15.sha(args.source),flow=vae15.sha(args.runs/args.job/'flow.pt'),no_action=m[3],
              per_parent=[],permutation=np.random.default_rng(args.seed).permutation(192).tolist() if args.shuffle else None)
    for i,(x0,a) in enumerate(zip(xs,aa)):
        if i>=args.limit:break
        tic=time.perf_counter()
        rgb,q=synth(m,x0,a,seed=args.seed,nfe=args.nfe,chunk=args.chunk,shuffle=args.shuffle)
        elapsed=time.perf_counter()-tic
        dest=out/f'{i:03}.npz'
        save(dest,rgb=rgb,q=q)
        row=dict(index=i,seconds=elapsed,sha=vae15.sha(dest),frames_s=(1 if m[3] else len(a))*a.shape[1]/elapsed,
                 peak_MiB=torch.cuda.max_memory_allocated()/2**20 if device.type=='cuda' else None)
        print(i,round(elapsed,3),round(row['frames_s'],2),dest.stat().st_size,flush=True)
        info['per_parent'].append(row)
        (out/'prediction.json').write_text(json.dumps(info,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=Path('data/dev_inputs.npz'))
    p.add_argument('--runs',type=Path,default=Path('runs'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--job',required=True)
    p.add_argument('--detail')
    p.add_argument('--device',default='cpu')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--seed',type=int,default=17)
    p.add_argument('--nfe',type=int,default=4)
    p.add_argument('--chunk',type=int,default=12)
    p.add_argument('--limit',type=int,default=1000000)
    p.add_argument('--shuffle',action='store_true')
    run(p.parse_args())
