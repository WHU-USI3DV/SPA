"""Generate training-only finite geometry and outlier supervision from raw data."""
import argparse,hashlib,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from runtime import KEYS,loader
from slope_depth.models.phase10c_v6r6b.config import Phase10CV6R6BConfig
from slope_depth.models.phase9g.supported_surface import sample_sources
from slope_depth.engine.phase10c_v6r3_reference import build_reference
from slope_depth.engine.phase10c_v6r5_geometry import query
from slope_depth.engine.phase10c_v6r6_targets import build_envelopes
from slope_depth.engine.phase10c_v6r3_cache import input_digest

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,obj): path.write_text(json.dumps(obj,indent=2))
@torch.no_grad()
def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',default='configs/paper.json'); p.add_argument('--output',required=True); p.add_argument('--limit',type=int,default=0); p.add_argument('--device',default='cuda')
    a=p.parse_args(); c=json.loads(Path(a.config).read_text()); options=Phase10CV6R6BConfig(**c['model_options']['phase10c_v6r6b'])
    if c['train_split']!= 'train_mount5000': raise ValueError('This release uses the paper training split train_mount5000')
    torch.set_num_threads(1); root=Path(a.output).resolve(); root.mkdir(parents=True,exist_ok=False)
    for kind in ('rule','outlier'): (root/kind/'frames').mkdir(parents=True)
    entries={'rule':[],'outlier':[]}; cc=dict(c,batch_size=1,workers=0)
    for batch in loader(cc,c['train_split'],limit=a.limit):
        inp={k:batch[k].to(a.device) for k in KEYS}; s=sample_sources(inp['sonar'],inp['range_max_m'],inp['hfov_rad'],inp['vfov_rad'],options.n_source,options.theta_sign)
        s=SimpleNamespace(**{k:v.cpu() if torch.is_tensor(v) else v for k,v in vars(s).items()}); inp={k:v.cpu() for k,v in inp.items()}
        aux=SimpleNamespace(inputs=inp,sources=s,frontend=None)
        digest=input_digest(aux,batch['depth'],batch['valid_mask'],0,options)
        refs=build_reference(aux,batch['depth'],batch['valid_mask'],SimpleNamespace(geometry_reference='GT',boundary_m=options.boundary_m,reference_grid=129))[0]
        size=max(1,max(len(r.segments) for r in refs)); seg=torch.zeros(1,len(refs),size,2,2); live=torch.zeros(1,len(refs),size,dtype=torch.bool)
        for i,r in enumerate(refs):
            n=len(r.segments); seg[0,i,:n]=r.segments; live[0,i,:n]=True
        q,ok=query(s.base_phi,seg,live); pool1=ok&s.source_valid&(s.budget>0); pool2=pool1.clone()
        for i in range(pool1.shape[1]):
            values=s.range_m[0,i,pool1[0,i]]
            pool2[0,i]&=len(torch.unique(values))>=3 and float(values.max()-values.min())>=options.amplitude_floor_m if len(values) else False
        rule=dict(segments=seg,segment_valid=live,q0=q,pool1=pool1,pool2=pool2)
        env=build_envelopes(batch['depth'],batch['valid_mask'],inp['K_crop'],inp['T_cam_from_sonar'],inp['hfov_rad'],inp['vfov_rad'],inp['sonar'].shape[-1],options.theta_sign)
        for kind,values in [('rule',rule),('outlier',env)]:
            rel='frames/'+digest+'.npz'; path=root/kind/rel
            np.savez_compressed(path,**{k:v[0].numpy() for k,v in values.items()})
            entries[kind].append(dict(scene_id=batch['scene_id'][0],input_sha256=digest,path=rel,sha256=sha(path)))
        print(json.dumps(dict(frames=len(entries['rule']),scene=batch['scene_id'][0])),flush=True)
    runtime={}
    for kind in entries:
        manifest=dict(status='complete',split=c['train_split'],fixed_test_accessed=False,sample_count=len(entries[kind]),entries=entries[kind],partial=bool(a.limit),frontend_sha256=sha(c['dav3_checkpoint']),geometry_options={k:getattr(options,k) for k in ('boundary_m','theta_sign','n_source')},amplitude_floor_m=options.amplitude_floor_m)
        if kind=='outlier': manifest['margin_m']=options.outlier_margin_m
        path=root/kind/'manifest.json'; write(path,manifest); runtime[kind+'_cache_manifest']=str(path); runtime[kind+'_cache_sha256']=sha(path)
    c['r6b_execution']=runtime; write(root/'train_config.json',c)
    print('Training config: '+str(root/'train_config.json'))
if __name__=='__main__': main()
