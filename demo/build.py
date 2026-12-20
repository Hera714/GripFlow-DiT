"""Build lossless UI assets from verified model outputs and corresponding references."""
from pathlib import Path
import hashlib, argparse, json
import numpy as np
from PIL import Image

CASES=[('test',7,113007,1,'回撤后抓住蓝罐'),('fresh',6,117006,1,'回撤后抓空'),
       ('fresh',3,117003,1,'误报抬起'),('fresh',4,117004,2,'漏报抬起')]

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def build(predictions,truth,out):
    assets=out/'assets'
    assets.mkdir(exist_ok=False,parents=True)
    catalog=[]
    proof={}
    for split,index,seed,branch,title in CASES:
        key=f'{index:03d}.npz'
        src=predictions[split]/key
        gt=truth[split]/key
        record=dict(seed=seed,branch=branch,title=title,split=split,clips=[])
        catalog.append(record)
        with np.load(gt) as f,np.load(src) as z:
            assert int(f['seed'])==seed
            init=f['rgb'][:,0]
            assert np.array_equal(init,z['rgb'][:,0]) and (init==init[0]).all()
            q=z['q']
            assert q.shape==(6,192,37)
            for name,frames,ht,grasp,lift in [
                ('pred',z['rgb'],q[...,19],q[...,27],q[...,29]),
                ('true',f['rgb'],f['obj'][:,1:,0,2],f['grasp'][:,1:,0],f['lift'][:,1:,0])]:
                assert frames.shape==(6,193,128,128,3)
                clips=[]
                for b in range(6):
                    array=np.zeros((196,128,128,3),np.uint8)
                    array[:193]=frames[b]
                    sheet=array.reshape(14,14,128,128,3).transpose(0,2,1,3,4).reshape(1792,1792,3)
                    path=assets/f'{seed}-{name}-{b}.webp'
                    Image.fromarray(sheet).save(path,lossless=True,method=2)
                    with Image.open(path) as im:assert np.array_equal(np.asarray(im),sheet)
                    url='assets/'+path.name
                    clips.append(dict(url=url,z=[None]+np.rint(1000*ht[b].astype(float)).astype(int).tolist(),
                        grasp=[None]+grasp[b].astype(float).round(5).tolist(),lift=[None]+lift[b].astype(float).round(5).tolist()))
                    proof[url]=dict(webp=sha(path),rgb=hashlib.sha256(frames[b].tobytes()).hexdigest())
                record['clips'].append(clips)
        print(seed,branch,title,flush=True)
    (out/'catalog.js').write_text('const SCENES='+json.dumps(catalog,ensure_ascii=False,separators=(',',':'),allow_nan=False)+';\n',encoding='utf-8')
    (out/'manifest.json').write_text(json.dumps(dict(seed=17,step_hz=20,sha256=proof),indent=2),encoding='utf-8')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--truth',type=Path,default=Path('data/truth'))
    ap.add_argument('--test',type=Path,required=True,help='Prediction folder 000.npz … 023.npz')
    ap.add_argument('--fresh',type=Path,required=True,help='Prediction folder 000.npz … 007.npz')
    ap.add_argument('--out',type=Path,required=True,help='Fresh directory for assets and catalog')
    args=ap.parse_args()
    build({'test':args.test,'fresh':args.fresh},{k:args.truth/k for k in ('test','fresh')},args.out)
