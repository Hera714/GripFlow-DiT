"""Run GripFlow-DiT on one initial frame and one or more ordered control sequences."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from predict15 import load,synth,save

def main():
    root=Path(__file__).resolve().parent
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path,help='NPZ with only x0 and a')
    p.add_argument('dest',type=Path,help='new output .npz')
    p.add_argument('--seed',type=int,default=17)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--video',type=Path,help='Optional lossless animated WebP file')
    p.add_argument('--branch',type=int,default=0,help='Zero-based action index for --video')
    args=p.parse_args()
    cfg=json.loads((root/'selection.json').read_text())
    torch.set_num_threads(args.threads)
    for name,sha in cfg['sha256'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=sha:
            raise ValueError(f'Weight checksum mismatch for {name}')
    with np.load(args.source,allow_pickle=False) as z:
        if set(z.files)!={'x0','a'}:raise ValueError('Only the initial RGB observation and commands are allowed')
        x,a=z['x0'],z['a']
    if a.ndim==2:a=a[None]
    if a.ndim!=3 or a.shape[1:]!=(192,7):raise ValueError('a must have shape (B,192,7) or (192,7)')
    if args.dest.exists():raise FileExistsError(args.dest)
    if args.video:
        from PIL import Image
        if args.video.suffix.lower()!='.webp' or not 0<=args.branch<len(a):
            p.error('Specify a new .webp path and a valid branch index')
        if args.video.exists() or args.video.resolve()==args.dest.resolve():
            raise FileExistsError(args.video)
    m=load(root/'runs',cfg['job'],torch.device('cpu'),cfg['detail'])
    rgb,q=synth(m,x,a,seed=args.seed,nfe=cfg['nfe'],chunk=cfg['chunk'])
    save(args.dest,rgb=rgb,q=q)
    if args.video:
        frames=[Image.fromarray(v) for v in rgb[args.branch]]
        with args.video.open('xb') as stream:
            frames[0].save(stream,format='WEBP',save_all=True,append_images=frames[1:],
                           loop=0,duration=50,lossless=True,method=1)
    print('rgb',rgb.shape,rgb.dtype,'q',q.shape,q.dtype)
if __name__=='__main__':main()
