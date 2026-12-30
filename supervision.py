"""Content-verified training caches. Never attached during evaluation."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from slope_depth.engine.phase10c_v6r3_cache import input_digest
class Cache:
    def __init__(self,path,digest,keys,config,frontend,train_split):
        self.root=Path(path).resolve().parent
        raw=Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=digest: raise RuntimeError('Cache manifest hash mismatch')
        m=json.loads(raw)
        if m['status']!='complete' or m['split']!=train_split or m['fixed_test_accessed']: raise RuntimeError('Training-only cache required')
        if 'frontend_sha256' in m and m['frontend_sha256']!=frontend: raise RuntimeError('Frontend mismatch')
        if 'geometry_options' in m and m['geometry_options']!={k:getattr(config,k) for k in ('boundary_m','theta_sign','n_source')}: raise RuntimeError('Geometry mismatch')
        if 'margin_m' in m and m['margin_m']!=config.outlier_margin_m: raise RuntimeError('Margin mismatch')
        self.entries={e['scene_id']:e for e in m['entries']}; self.keys=keys
        if len(self.entries)!=m['sample_count']: raise RuntimeError('Duplicate cache scenes')
        if m.get('amplitude_floor_m',config.amplitude_floor_m)!=config.amplitude_floor_m: raise RuntimeError('Shape threshold mismatch')
    def get_batch(self,aux,target,valid,c):
        arrays=[]
        for i,scene in enumerate(aux.scene_ids):
            e=self.entries[scene]
            if input_digest(aux,target,valid,i,c)!=e['input_sha256']: raise RuntimeError('Cache input mismatch: '+scene)
            path=(self.root/e['path']).resolve()
            if self.root not in path.parents or hashlib.sha256(path.read_bytes()).hexdigest()!=e['sha256']: raise RuntimeError('Cache payload mismatch')
            with np.load(path,allow_pickle=False) as f: arrays.append({k:f[k].copy() for k in self.keys})
        out={}
        for k in self.keys:
            values=[a[k] for a in arrays]
            if k in ('segments','segment_valid'):
                size=max(v.shape[1] for v in values)
                values=[np.pad(v,[(0,0),(0,size-v.shape[1])]+[(0,0)]*(v.ndim-2)) for v in values]
            out[k]=torch.as_tensor(np.stack(values),device=target.device)
        return out
def attach(net,config):
    c=config['r6b_execution']
    net.rule_cache=Cache(c['rule_cache_manifest'],c['rule_cache_sha256'],('segments','segment_valid','q0','pool1','pool2'),net.config,net.frontend_hash,config['train_split'])
    net.outlier_cache=Cache(c['outlier_cache_manifest'],c['outlier_cache_sha256'],('r_min','r_max','count'),net.config,net.frontend_hash,config['train_split'])
