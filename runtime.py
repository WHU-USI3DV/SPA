import json, random
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from slope_depth.models.phase10c_v6r6b.model import Phase10CV6R6BModel
from slope_depth.data.sonarsweep import SonarSweepDataset, collate_samples
from slope_depth.evaluation.metrics import DepthMetrics, metric_mask, radial_to_z_factor
KEYS = ('rgb_crop','rgb_full','sonar','K_crop','T_cam_from_sonar','range_max_m','hfov_rad','vfov_rad','crop_box_xyxy')

PROTOCOLS = {
    "train_60": ("val_20", "test_20", "pretrained/spa_o.pth"),
    "train_mount5000": ("val_mount5000", "test_mount5200_20260922", "pretrained/spa_oe.pth"),
}


def protocol(config):
    train = config["train_split"]
    if train not in PROTOCOLS:
        raise ValueError("Expected train_60 or train_mount5000")
    val, test, checkpoint = PROTOCOLS[train]
    if config["val_split"] != val or config.get("test_split", test) != test:
        raise ValueError("Inconsistent train, validation and test splits")
    return test, config.get("checkpoint", checkpoint)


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
def evaluate(net, batches, device, *, depth_axis="radial"):
    """Keep radial validation for checkpoint selection. Test explicitly selects z."""
    if depth_axis not in ("z", "radial"):
        raise ValueError(depth_axis)
    net.eval()
    metrics = DepthMetrics()
    frames = empty_frames = 0
    for batch in batches:
        result = forward(net, batch, device)
        pred, target = result.prediction, result.target
        mask = metric_mask(target, result.valid_mask, 0.5, 4.5)
        frames += len(batch["scene_id"])
        empty_frames += int((~mask.flatten(1).any(dim=1)).sum())
        if depth_axis == "z":
            factor = radial_to_z_factor(batch["K_crop"].to(target), *target.shape[-2:])
            pred, target = pred * factor, target * factor
        metrics.update(pred, target, mask)
    if not frames:
        raise RuntimeError("Empty evaluation split")
    if not metrics.count:
        raise RuntimeError("No valid evaluation pixels in split")
    return dict(metrics.result(), frames=frames, empty_frames=empty_frames,
                depth_axis=depth_axis, radial_mask_m=[0.5, 4.5])
