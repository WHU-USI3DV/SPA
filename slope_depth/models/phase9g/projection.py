from __future__ import annotations
import torch
from torch.nn import functional as F
from ..geometry import SlopeSurfaceGenerator
from .contracts import ProjectionResult

def sample_map(value, uv, mode='bilinear'):
    (b, _, h, w) = value.shape
    shape = uv.shape[1:-1]
    grid = uv.reshape(b, -1, 2) * uv.new_tensor([2 / max(w - 1, 1), 2 / max(h - 1, 1)]) - 1
    sampled = F.grid_sample(value, grid[:, None], mode=mode, align_corners=True, padding_mode='zeros')
    return sampled[:, :, 0].transpose(1, 2).reshape(b, *shape, value.shape[1])

def project(range_m, theta, phi, valid, K, T, frontend):
    points = SlopeSurfaceGenerator.polar_points(range_m, theta, phi)
    camera = SlopeSurfaceGenerator.transform(points, T)
    (uv, radial, front) = SlopeSurfaceGenerator.project(camera, K)
    (h, w) = frontend.d0.shape[-2:]
    physical = valid & front & torch.isfinite(uv).all(-1) & torch.isfinite(radial) & (radial > 0)
    in_roi = physical & (uv[..., 0] >= 0) & (uv[..., 0] <= w - 1) & (uv[..., 1] >= 0) & (uv[..., 1] <= h - 1)
    d0 = sample_map(frontend.d0, uv).squeeze(-1)
    cv = sample_map(frontend.visual_reliability, uv).squeeze(-1)
    reference = in_roi & (d0 > 0) & torch.isfinite(d0)
    confidence = torch.where(reference, cv * torch.exp(-(radial.clamp_min(1e-06).log() - d0.clamp_min(1e-06).log()).abs()), 0)
    return ProjectionResult(uv, camera, radial, camera[..., 2], physical, in_roi, reference, d0, cv, confidence)

def backproject_radial(depth, K):
    (b, _, h, w) = depth.shape
    (y, x) = torch.meshgrid(torch.arange(h, device=depth.device, dtype=depth.dtype), torch.arange(w, device=depth.device, dtype=depth.dtype), indexing='ij')
    pixel = torch.stack((x, y, torch.ones_like(x)), -1).expand(b, h, w, 3)
    ray = torch.einsum('bij,bhwj->bhwi', torch.linalg.inv(K), pixel)
    ray = F.normalize(ray, dim=-1)
    return depth[:, 0, :, :, None] * ray
