from __future__ import annotations
import math
import numpy as np
import torch
from torch import Tensor

def metric_mask(target: Tensor, dataset_mask: Tensor, minimum=None, maximum=None) -> Tensor:
    mask = dataset_mask.bool() & torch.isfinite(target) & (target > 0)
    if minimum is not None:
        mask &= target >= minimum
    if maximum is not None:
        mask &= target <= maximum
    return mask

def radial_to_z_factor(K_crop: Tensor, height: int, width: int) -> Tensor:
    """Return the optical-axis component of each unit camera ray (B,1,H,W)."""
    v, u = torch.meshgrid(torch.arange(height, device=K_crop.device),
                          torch.arange(width, device=K_crop.device), indexing="ij")
    pixels = torch.stack((u, v, torch.ones_like(u))).reshape(3, -1).to(K_crop)
    rays = torch.linalg.solve(K_crop, pixels)
    factor = rays[:, 2] / torch.linalg.vector_norm(rays, dim=1)
    if not torch.isfinite(factor).all() or (factor <= 0).any():
        raise ValueError("Invalid camera rays for depth evaluation")
    return factor.reshape(-1, 1, height, width)


class DepthMetrics:
    """Pixel-weighted metrics with an exact pixel absolute-error P90."""

    def __init__(self) -> None:
        self.count = 0
        self.abs_sum = 0.0
        self.abs_rel_sum = 0.0
        self.sq_sum = 0.0
        self.delta = np.zeros(3, dtype=np.int64)
        self.bad10 = 0
        self.bad20 = 0
        self._absolute_errors: list[np.ndarray] = []

    def update(self, prediction: Tensor, target: Tensor, mask: Tensor) -> dict:
        prediction = prediction[mask].detach().float().clamp(1e-06, 1000)
        target = target[mask].detach().float().clamp(1e-06, 1000)
        if not target.numel():
            return {'valid_pixels': 0, 'rmse_m': None}
        difference = prediction - target
        absolute = difference.abs()
        ratio = torch.maximum(prediction / target, target / prediction)
        count = int(target.numel())
        self.count += count
        self.abs_sum += float(absolute.sum())
        self.abs_rel_sum += float((absolute / target).sum())
        self.sq_sum += float(difference.square().sum())
        for (index, threshold) in enumerate((1.25, 1.25 ** 2, 1.25 ** 3)):
            self.delta[index] += int((ratio < threshold).sum())
        self.bad10 += int((absolute > 0.1).sum())
        self.bad20 += int((absolute > 0.2).sum())
        self._absolute_errors.append(absolute.cpu().numpy())
        return {'valid_pixels': count, 'rmse_m': math.sqrt(float(difference.square().mean())), 'mae_m': float(absolute.mean())}

    def result(self) -> dict:
        if not self.count:
            return {key: None for key in ('rmse_m', 'mae_m', 'abs_rel', 'delta1', 'delta2', 'delta3', 'pixel_abs_error_p90_m', 'bad_0_10m_pct', 'bad_0_20m_pct')} | {'valid_pixels': 0}
        errors = np.concatenate(self._absolute_errors)
        return {'valid_pixels': self.count, 'rmse_m': math.sqrt(self.sq_sum / self.count), 'mae_m': self.abs_sum / self.count, 'abs_rel': self.abs_rel_sum / self.count, 'delta1': self.delta[0] / self.count, 'delta2': self.delta[1] / self.count, 'delta3': self.delta[2] / self.count, 'pixel_abs_error_p90_m': float(np.quantile(errors, 0.9)), 'bad_0_10m_pct': 100.0 * self.bad10 / self.count, 'bad_0_20m_pct': 100.0 * self.bad20 / self.count}
