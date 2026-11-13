import json, random
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from slope_depth.models.phase10c_v6r6b.model import Phase10CV6R6BModel
from slope_depth.data.sonarsweep import SonarSweepDataset, collate_samples
from slope_depth.evaluation.metrics import DepthMetrics, metric_mask
KEYS = ('rgb_crop','rgb_full','sonar','K_crop','T_cam_from_sonar','range_max_m','hfov_rad','vfov_rad','crop_box_xyxy')
def seed(value):
    random.seed(value); np.random.seed(value); torch.manual_seed(value); torch.cuda.manual_seed_all(value)
def model(config, device):
    return Phase10CV6R6BModel(config['model_options']['phase10c_v6r6b'], config['dav3_checkpoint']).to(device)
def loader(config, split, training=False, limit=0):
    ds=SonarSweepDataset(config['data_root'],split)
    if limit: ds=Subset(ds,range(min(limit,len(ds))))
    return DataLoader(ds,batch_size=config['batch_size'] if training else 1,shuffle=training,num_workers=config['workers'],collate_fn=collate_samples)
def forward(net,batch,device):
    output=net(**{k:batch[k].to(device) for k in KEYS})
    if not torch.isfinite(output['depth']).all(): raise FloatingPointError('Nonfinite prediction')
    if net.training: output['phase10c_v6r6b_aux'].scene_ids=tuple(batch['scene_id'])
    return SimpleNamespace(prediction=output['depth'],target=batch['depth'].to(device),valid_mask=batch['valid_mask'].to(device),aux=output)
def restore(net,path):
    payload=torch.load(path,map_location='cpu',weights_only=False)
    missing,unexpected=net.load_state_dict(payload['state_dict'],strict=False)
    if unexpected or any(not k.startswith('frontend.') for k in missing): raise RuntimeError((missing,unexpected))
    return payload
@torch.no_grad()
def evaluate(net,batches,device):
    net.eval(); metrics=DepthMetrics(); frames=0
    for batch in batches:
        result=forward(net,batch,device)
        mask=metric_mask(result.target,result.valid_mask,.5,4.5)
        if not mask.any(): raise RuntimeError('No valid evaluation pixels')
        metrics.update(result.prediction,result.target,mask); frames+=len(batch['scene_id'])
    if not frames: raise RuntimeError('Empty evaluation split')
    return dict(metrics.result(),frames=frames)
